"""The class ramjet test runs on Modal. Each container boots from the build image,
brings its /pytorch to your working tree once, and then serves calls. It is imported
in the containers, so it uses only the standard library and modal."""

import contextlib
import gzip
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict

import modal


ROOT = "/pytorch"
# Your changes since the build image's commit, where test.py mounts them
CHANGES = "/tmp/ramjet/changes.tar"
DELETED = "/tmp/ramjet/deleted"  # paths, NUL-separated
TAIL = 2000  # characters of a failed collect's output to return
# pytest's plugin that names the tests marked @serialTest
SERIAL = "tools.ramjet.serial"
# Single-file shards with at most this many tests pass each node id directly to
# pytest via --pytest-single-test so pytest skips collecting the rest of the file
DIRECT_TARGET_LIMIT = 64
# The files a container lists the tests of at once: the fastest tried, in one that
# may use 16 CPUs more than its cores. More files are listed by forks of FORKS
AT_ONCE = 16
FORKS = str(Path(__file__).with_name("collect.py"))
# A container gives up on a file's tests, which it lists in seconds, after
# COLLECT_SECONDS, and on a shard, which is planned to take a few minutes, after
# GIVE_UP_SECONDS; Modal ends any call a little later, at CALL_SECONDS
COLLECT_SECONDS = 5 * 60
GIVE_UP_SECONDS = 30 * 60
CALL_SECONDS = GIVE_UP_SECONDS + 5 * 60
TELL_SECONDS = 2  # between two words of how far a shard is, for test.py's progress
# What run_test.py prints as it starts a test file and as it ends
PROCESS = re.compile(rb"(Running|Finished) (\S+) \d+/\d+ \.\.\. \[")
# Where torchci's plugin names the test a process runs, for run_test.py: its
# report_inflight in pytest's cache, under conftest's STEPCURRENT_CACHE_DIR and the
# test file's name, which may have a directory
IN_FLIGHT = ".pytest_cache/v/cache/stepcurrent/**/report_inflight"
# CI's list of disabled tests, fetched as run_test.py fetches it in CI, to where
# --import-disabled-tests reads it
DISABLED = "from tools.stats import import_test_stats as stats; "
DISABLED += "stats.get_disabled_tests('test')"
# How run_test.py runs test files, as this prints it in /pytorch/test: the files it
# runs with nothing beside them, and the files it runs in this container at all.
# Those it asks last: it takes the others out of its TESTS
ALLOWS = "import json, run_test as rules; "
ALLOWS += "alone = [name for name in rules.TESTS if rules.must_serial(name)]; "
ALLOWS += "runs = rules.get_selected_tests(rules.parse_args()); "
ALLOWS += "print(json.dumps({'alone': alone, 'runs': runs}))"
# What prints the MiB in use on each GPU, every so many milliseconds
GPU_MEMORY = "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits"
GPU_MEMORY += " --loop-ms={}"


class Collected(TypedDict):
    name: str  # the test file, as run_test.py names it: nn/test_init
    ids: list[str]  # as pytest prints them: test/test_nn.py::TestNN::test_linear
    serial: list[str]  # the file's tests marked @serialTest, whatever leaves them out
    error: str  # the end of the output if collecting failed, else empty
    seconds: float  # how long collecting took
    container: str  # Modal's id for the container that did it
    alone: bool  # whether run_test.py runs the file with nothing beside it
    runs: bool  # whether run_test.py runs the file in this container: if not, no ids


class Ran(TypedDict):
    shard: int  # the number test.py gave it
    code: int | None  # run_test.py's exit code; None if GIVE_UP_SECONDS ended it
    reports: dict[str, str]  # torchci's reports by file name: a JSON line per test run
    output: bytes  # what run_test.py printed, gzipped
    seconds: float  # how long the shard took
    container: str  # Modal's id for the container that ran it
    cores: float  # how many its processes kept busy, on average
    memory: int  # the most MiB in use in the container while it ran
    gpu_memory: int  # the most MiB in use on a GPU


Test = tuple[str, str, str]  # as torchci identifies it: file, suite and case name
# How far a shard is: how many tests of each of its files have ended, and the files
# currently running, each with the test it runs or ran last, if it has had one
Said = tuple[dict[str, int], dict[str, Test | None]]


def identity(nodeid: str) -> Test:
    """How torchci identifies the test with a node id: by its file, innermost class
    and name."""
    path, bracket, parameters = nodeid.partition("[")  # which may hold a :: too
    file, *classes, case = path.split("::")
    return file, classes[-1] if classes else "", f"{case}{bracket}{parameters}"


@dataclass
class Watch:
    """How far a shard is, read from what run_test.py and its test processes write
    as they run."""

    reports: Path  # torchci's, for the shard: each gets a line as a test's run ends
    output: Path  # what run_test.py prints: see PROCESS
    where: dict[Test, str]  # the test file that runs each of the shard's tests
    read: dict[Path, int] = field(default_factory=dict)  # bytes of each, so far
    ended: set[Test] = field(default_factory=set)
    running: dict[str, Test | None] = field(default_factory=dict)

    def fresh(self, path: Path) -> list[bytes]:
        """The lines a file has gained since the last look."""
        with open(path, "rb") as file:
            file.seek(self.read.get(path, 0))
            *lines, rest = file.read().split(b"\n")  # the last: being written
            self.read[path] = file.tell() - len(rest)
        return lines

    def look(self) -> Said:
        """What the shard's test files have done, and do now: see Said."""
        for path in self.reports.glob("*.jsonl"):
            for line in self.fresh(path):
                with contextlib.suppress(ValueError, KeyError):  # torn, or no run
                    run = json.loads(line)
                    if run["type"] == "run":
                        self.ended.add((run["file"], run["suite"], run["case_name"]))
        for line in self.fresh(self.output):
            if printed := PROCESS.match(line):
                name = printed[2].decode(errors="replace")
                if printed[1] == b"Running":
                    self.running[name] = None
                else:
                    self.running.pop(name, None)
        for path in Path(ROOT).glob(IN_FLIGHT):
            # Gone, being written, or of a test that is not this shard's
            with contextlib.suppress(OSError, ValueError, KeyError):
                flight = json.loads(path.read_text())
                if flight and flight["path"].startswith(f"{self.reports}/"):
                    named = flight["test"]
                    test = named["file"], named["suite"], named["case_name"]
                    if (file := self.where.get(test)) in self.running:
                        self.running[file] = test
        done = Counter(self.where[test] for test in self.ended & self.where.keys())
        return dict(done), dict(self.running)


def environ() -> dict[str, str]:
    """The environment of what a container runs in /pytorch."""
    # Modal's PYTHONPATH holds its own packages and the tools/ it mounts to import
    # this module, which would shadow /pytorch/tools; the image sets none
    return {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}


def narrow_targets(tests: Mapping[str, list[str]]) -> list[str]:
    """Pytest targets (relative to /pytorch/test) to pass via --pytest-single-test
    for a single-file shard so pytest avoids collecting the rest of the file. Empty
    for multi-file shards or large multi-class shards, where --nodeid-file selects."""
    if len(tests) != 1:
        return []
    name, ids = next(iter(tests.items()))
    prefix = f"test/{name}.py::"
    if not ids or any(not nid.startswith(prefix) for nid in ids):
        return []
    if len(ids) <= DIRECT_TARGET_LIMIT:
        return [nid.removeprefix("test/") for nid in ids]
    parents = {nid.partition("[")[0].split("::", 2)[1] for nid in ids}
    if len(parents) == 1:
        return [f"{name}.py::{next(iter(parents))}"]
    return []


def listing(
    name: str,
    pytest_args: list[str],
    serial: str,
    targets: Sequence[str] = (),
) -> list[str]:
    """What python gets, in /pytorch/test, to list the tests of one of run_test.py's
    test files. ramjet's plugin writes those marked @serialTest to serial."""
    # Launched as run_test.py launches it, so the file's __main__ guard decides
    # here too: pytest alone collects files that guard never lets run. And with
    # CI's slow list, as a shard's launch has it: the tests on it run only where
    # PYTORCH_TEST_WITH_SLOW is set, and one listed that doesn't run counts as
    # not run
    launch = [f"{name}.py", "--use-pytest", "--collect-only", "--import-slow-tests"]
    plugins = ["-p", SERIAL, f"--ramjet-serial={serial}"]
    scoped = [
        arg
        for target in targets
        for arg in ("--pytest-single-test", target.removeprefix("test/"))
    ]
    # Last, so a -v among your arguments can't turn the ids into a tree
    return [*launch, *plugins, *scoped, *pytest_args, "--verbosity=-1"]


def allows() -> dict[str, Any]:
    """How run_test.py runs test files in this container: see ALLOWS."""
    output = {"capture_output": True, "text": True}
    command = [sys.executable, "-c", ALLOWS]
    done = subprocess.run(command, cwd=f"{ROOT}/test", env=environ(), **output)
    if done.returncode != 0:
        raise RuntimeError(f"can't read the container:\n{done.stderr[-TAIL:]}")
    return json.loads(done.stdout.splitlines()[-1])


def in_use() -> int:
    """The MiB of memory in use in this container, each page once, as its cgroup
    counts them. Its processes' own counts add up to several times that: each
    names the pages it shares with others."""
    kib = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, _, rest = line.partition(":")
        kib[name] = int(rest.split()[0])
    return (kib["MemTotal"] - kib["MemAvailable"]) // 1024


@contextlib.contextmanager
def gauged() -> Iterator[list[int]]:
    """For the block, the MiB in use on each GPU are read every TELL_SECONDS: after
    it, the list holds them. None without nvidia-smi, as where there is no GPU."""
    read: list[int] = []
    every = GPU_MEMORY.format(int(1000 * TELL_SECONDS)).split()
    pipes = {"stdout": subprocess.PIPE, "stderr": subprocess.DEVNULL, "text": True}
    try:
        gauge = subprocess.Popen(every, **pipes)
    except OSError:
        yield read
        return
    try:
        yield read
    finally:
        gauge.kill()
        said, _ = gauge.communicate()
        read += [int(mib) for mib in said.split() if mib.isdigit()]


def fetch_disabled(output: Any = None, env: dict[str, str] | None = None) -> bool:
    """Download CI's disabled-tests list once per container."""
    done = subprocess.run(
        [sys.executable, "-c", DISABLED],
        cwd=ROOT,
        env=environ() if env is None else env,
        stdout=subprocess.DEVNULL if output is None else output,
        stderr=subprocess.DEVNULL if output is None else subprocess.STDOUT,
    )
    return done.returncode == 0


_FETCH_LOCK = threading.Lock()
_ALLOWS_LOCK = threading.Lock()
# The slots of this container that a shard has: Modal runs several shards in it at
# once, and each says which it has, for test.py's progress
_SLOTS: set[int] = set()
_SLOTS_LOCK = threading.Lock()


@contextlib.contextmanager
def slot() -> Iterator[int]:
    """For the block, the lowest of this container's slots that no shard has, from 1."""
    with _SLOTS_LOCK:
        mine = min(set(range(1, len(_SLOTS) + 2)) - _SLOTS)
        _SLOTS.add(mine)
    try:
        yield mine
    finally:
        _SLOTS.discard(mine)


class Worker:
    allows: dict[str, Any] | None = None
    disabled: Future[bool] | None = None
    fetched = False  # CI's list of disabled tests, which a container fetches once

    def _allows(self) -> dict[str, Any]:
        """Read allows lazily on first collect() so containers that only run
        shards skip an extra torch-importing subprocess."""
        if self.allows is None:
            with _ALLOWS_LOCK:
                if self.allows is None:
                    self.allows = allows()
        return self.allows

    @modal.enter()
    def sync(self) -> None:
        """Once per container, what run.sync_files does to a runner: rm for the files
        deleted, then a tar of those changed."""
        for path in filter(None, Path(DELETED).read_text().split("\0")):
            Path(ROOT, path).unlink(missing_ok=True)
        if Path(CHANGES).stat().st_size:  # empty when no file changed
            subprocess.run(["tar", "-xf", CHANGES], cwd=ROOT, check=True)
        # Download CI's disabled-tests list once so concurrent run() calls never race
        pool = ThreadPoolExecutor(1)
        self.disabled = pool.submit(fetch_disabled)
        pool.shutdown(wait=False)

    @modal.method()
    def collect(
        self,
        names: list[str],
        pytest_args: list[str],
        queue: str,
        targets: Mapping[str, list[str]] | None = None,
    ) -> list[Collected]:
        """collect_file's answer for each test file named, in the order of names. As
        a file's tests are listed, name it on the queue with that id, for test.py's
        progress."""
        told = modal.Queue.from_id(queue)
        found = {}
        for file in self.files(names, pytest_args, targets):
            found[file["name"]] = file
            # Without waiting: the files are listed whether or not the queue takes it
            with contextlib.suppress(Exception):
                told.put(file["name"], block=False)
        return [found[name] for name in names]

    def files(
        self,
        names: list[str],
        pytest_args: list[str],
        targets: Mapping[str, list[str]] | None = None,
    ) -> Iterator[Collected]:
        """collect_file's answer for each test file named, as it comes. A file that
        run_test.py doesn't run in this container has no tests to list. Of the
        others, AT_ONCE are listed at a time. Up to as many, each by a process of
        its own. More, by forks of one process, and those that fail there by a
        process of their own after all: a file's failure is always that of its own
        process."""
        runs = set(self._allows()["runs"])
        for name in names:
            if name not in runs:
                yield self.answer(name, ("", ""), "", 0.0)
        left = [name for name in names if name in runs]
        if len(left) > AT_ONCE:
            left = yield from self.fork(left, pytest_args, targets)
        with ThreadPoolExecutor(AT_ONCE) as pool:

            def one(name: str) -> Collected:
                file_targets = targets.get(name, ()) if targets else ()
                return self.collect_file(name, pytest_args, file_targets)

            yield from pool.map(one, left)

    def fork(
        self,
        names: list[str],
        pytest_args: list[str],
        targets: Mapping[str, list[str]] | None = None,
    ) -> Generator[Collected, None, list[str]]:
        """collect_file's answer for each file that FORKS lists the tests of, as its
        fork ends. Return the other files: those that failed there, and those it
        had left when it died."""
        with tempfile.TemporaryDirectory() as scratch:
            wrote, jobs = {}, []
            for number, name in enumerate(names):
                # What the file prints, and what the serial plugin writes
                files = [f"{scratch}/{number}.{k}" for k in ("out", "serial")]
                for file in files:  # empty, for a file that starts no pytest
                    Path(file).touch()
                file_targets = targets.get(name, ()) if targets else ()
                argv = listing(name, pytest_args, files[1], targets=file_targets)
                jobs.append({"file": name, "argv": argv, "out": files[0]})
                wrote[name] = files
            work = {"jobs": jobs, "at_once": AT_ONCE, "seconds": COLLECT_SECONDS}
            Path(scratch, "work.json").write_text(json.dumps(work))
            command = [sys.executable, "-bb", FORKS, f"{scratch}/work.json"]
            # A session of its own, so that its forks can be ended with it
            where = {"cwd": f"{ROOT}/test", "env": environ(), "start_new_session": True}
            read, write = os.pipe()
            forks = subprocess.Popen(command, stdout=write, **where)
            os.close(write)
            with forks, open(read) as said:
                try:
                    for line in said:
                        name, code, seconds = json.loads(line)
                        if code == 0:
                            files = wrote.pop(name)
                            texts = [Path(f).read_text(errors="replace") for f in files]
                            yield self.answer(name, texts, "", seconds)
                finally:  # also when the caller wants no more
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(forks.pid, signal.SIGKILL)
        return list(wrote)

    def _run_collect(
        self, name: str, pytest_args: list[str], targets: Sequence[str]
    ) -> tuple[int, tuple[str, str], str]:
        where = {"cwd": f"{ROOT}/test", "env": environ(), "timeout": COLLECT_SECONDS}
        output = {"capture_output": True, "text": True, "errors": "replace"}
        with tempfile.NamedTemporaryFile("r") as serial:
            command = [sys.executable, "-bb"]
            command += listing(name, pytest_args, serial.name, targets)
            try:
                done = subprocess.run(command, **where, **output)
            except subprocess.TimeoutExpired:
                slow = f"still collecting after {COLLECT_SECONDS} s"
                done = subprocess.CompletedProcess(command, 1, "", slow)
            error = ""
            if done.returncode:  # with nothing printed, as when a signal ends it
                said = (done.stderr + done.stdout)[-TAIL:]
                error = said or f"python exited with {done.returncode}"
            wrote = done.stdout, serial.read()
        return done.returncode, wrote, error

    def collect_file(
        self,
        name: str,
        pytest_args: list[str],
        targets: Sequence[str] = (),
    ) -> Collected:
        """The tests run_test.py would run here from one of its test files, listed
        by a process of its own."""
        start = time.monotonic()
        returncode, wrote, error = self._run_collect(name, pytest_args, targets)
        # If one of multiple scoped targets does not exist (pytest exit 4), retry
        # collecting the whole file so valid sibling targets still collect while
        # keeping the missing-target error loud
        keep_ids = False
        if len(targets) > 1 and returncode == 4 and "ERROR: not found:" in error:
            missing = "\n".join(
                line[idx:]
                for line in error.splitlines()
                if (idx := line.find("ERROR: not found:")) >= 0
            )
            rc2, wrote2, error2 = self._run_collect(name, pytest_args, ())
            if not rc2:
                wrote, error, keep_ids = wrote2, missing, True
            else:
                wrote, error = wrote2, error2
        return self.answer(
            name, wrote, error, time.monotonic() - start, keep_ids=keep_ids
        )

    def answer(
        self,
        name: str,
        wrote: Iterable[str],
        error: str,
        seconds: float,
        keep_ids: bool = False,
    ) -> Collected:
        """What listing a file's tests came to. Of wrote, the first is what the file
        printed and the second what ramjet's serial plugin wrote, which is nothing
        if the file started no pytest. error is the end of what it said if it failed."""
        printed, serial = wrote
        prefix = f"test/{name}.py::"  # the other lines are the file's own output
        drop = bool(error) and not keep_ids
        lines = [] if drop else printed.splitlines()
        allows_data = self._allows()
        return {
            "name": name,
            "ids": [line for line in lines if line.startswith(prefix)],
            "serial": [] if drop else list(filter(None, serial.split("\n"))),
            "error": error,
            "seconds": seconds,
            "container": os.environ.get("MODAL_TASK_ID", ""),
            "alone": name in allows_data["alone"],
            "runs": name in allows_data["runs"],
        }

    @modal.method()
    def run(
        self,
        shard: int,
        tests: dict[str, list[str]],
        queue: str,
        threads: int,
        args: list[str],
        slots: int = 1,
    ) -> Ran:
        """Run a single-process shard: some tests, by node id, of some of
        run_test.py's test files, with so many threads, a failure retried in a new
        process, and without the tests on CI's slow and disabled lists. When Modal
        runs `slots` > 1 shards concurrently in one container, sets
        NUM_PARALLEL_PROCS so PyTorch's common_utils caps per-process CUDA memory as
        CI does. As the shard starts, and then every TELL_SECONDS in which progress
        changed, report which slot it has and how far its files are on the queue."""
        python, env, start = sys.executable, environ(), time.monotonic()
        env["PYTORCH_TEST_RUN_EVERYTHING_IN_SERIAL"] = "1"
        if slots > 1:
            env["NUM_PARALLEL_PROCS"] = str(slots)
        else:
            env.pop("NUM_PARALLEL_PROCS", None)
        # Modal sets every library's threads to the container's cores, which suits
        # one process: so many of them wait on each other more than they work
        libraries = {name for name in env if name.endswith("_NUM_THREADS")}
        libraries |= {"OMP_NUM_THREADS", "MKL_NUM_THREADS"}  # which torch reads
        env |= dict.fromkeys(libraries, str(threads))
        container = os.environ.get("MODAL_TASK_ID", "")
        told = modal.Queue.from_id(queue)
        last: Said = ({}, {})
        with slot() as mine, tempfile.TemporaryDirectory() as scratch:
            # Without waiting: the shard runs whether or not the queue takes it
            with contextlib.suppress(Exception):
                told.put((shard, container, mine, *last), block=False)
            ids, reports = Path(scratch, "ids"), Path(scratch, "reports")
            ids.write_text("\n".join(i for run in tests.values() for i in run))
            narrow = narrow_targets(tests)
            base = [python, "test/run_test.py", "--keep-going", "--pipe-logs"]
            base += [f"--save-torchci-reports={reports}", "-i", *tests, "--"]
            # What run_test.py hands each of its test files, which all read the ids.
            # Disable PruneSkipsPlugin so skipped tests still write a torchci run line
            # instead of disappearing and counting as not_run
            scoped = [arg for t in narrow for arg in ("--pytest-single-test", t)]
            tail = [f"--nodeid-file={ids}", "-p", "no:prune_skips_plugin"]
            tail += ["--import-slow-tests", "--import-disabled-tests", *args]
            launch = [*base, *scoped, *tail]
            with open(Path(scratch, "output"), "w+b") as printed, gauged() as on_gpus:
                if self.disabled is not None and not self.fetched:
                    self.fetched = self.disabled.result()
                if not self.fetched:
                    with _FETCH_LOCK:
                        if not self.fetched:
                            self.fetched = fetch_disabled(printed, env)
                names = {
                    identity(nodeid): file
                    for file, nodeids in tests.items()
                    for nodeid in nodeids
                }
                began = time.monotonic()
                memory, busy = 0, 0.0
                code: int | None = None
                attempts = [launch]
                while attempts:
                    cmd = attempts.pop(0)
                    printed.flush()
                    offset = printed.seek(0, os.SEEK_END)
                    out_path = Path(printed.name)
                    watch = Watch(reports, out_path, names, read={out_path: offset})
                    # A session of its own, so giving up ends its test processes too
                    process = subprocess.Popen(
                        cmd,
                        cwd=ROOT,
                        env=env,
                        stdout=printed,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    last_poll, code = time.monotonic(), None
                    while time.monotonic() - start < GIVE_UP_SECONDS:
                        pid, status, rusage = os.wait4(process.pid, os.WNOHANG)
                        if pid:
                            code = os.waitstatus_to_exitcode(status)
                            process.returncode = code
                            busy += rusage.ru_utime + rusage.ru_stime
                            break
                        now = time.monotonic()
                        if now - last_poll >= TELL_SECONDS:
                            last_poll = now
                            memory = max(memory, in_use())
                            with contextlib.suppress(Exception):  # as above
                                if (seen := watch.look()) != last:
                                    told.put(
                                        (shard, container, mine, *seen), block=False
                                    )
                                    last = seen
                        time.sleep(min(0.05, TELL_SECONDS / 2))
                    else:
                        os.killpg(process.pid, signal.SIGKILL)
                        _, status, rusage = os.wait4(process.pid, 0)
                        process.returncode = os.waitstatus_to_exitcode(status)
                        busy += rusage.ru_utime + rusage.ru_stime
                    # If one of multiple narrowed targets does not exist, pytest
                    # aborts before running any sibling test; retry without
                    # --pytest-single-test so --nodeid-file runs the valid ones
                    if (
                        len(narrow) > 1
                        and cmd is launch
                        and code not in (None, 0)
                        and not any(reports.glob("*.jsonl"))
                    ):
                        printed.flush()
                        printed.seek(offset)
                        if b"ERROR: not found:" in printed.read():
                            printed.seek(0, os.SEEK_END)
                            printed.write(
                                b"\n[ramjet] retrying without --pytest-single-test "
                                b"so valid targets still run\n"
                            )
                            printed.flush()
                            attempts.append([*base, *tail])
                took = max(time.monotonic() - began, 1e-6)
                printed.seek(0)
                said = gzip.compress(printed.read())
            found = sorted(reports.glob("*.jsonl"))
            return {
                "shard": shard,
                "code": code,
                "reports": {path.name: path.read_text() for path in found},
                "output": said,
                "seconds": time.monotonic() - start,
                "container": container,
                "cores": busy / took,
                "memory": memory,
                "gpu_memory": max(on_gpus, default=0),
            }


# Separate Modal classes sharing Worker's implementation so test.py can run
# concurrent workers and isolated solo workers on one App without colliding on
# class name
class PoolWorker(Worker):
    pass


class SoloWorker(Worker):
    pass
