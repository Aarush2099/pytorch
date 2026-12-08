"""ramjet test: run the tests under the paths you name on Modal containers, or list
the shards. Containers use Modal's native input concurrency (@modal.concurrent) so
each call runs one pytest process and idle slots immediately pull the next shard,
while @serialTest and alone files run isolated on single-input containers."""

import contextlib
import gzip
import itertools
import json
import math
import queue as stdlib_queue
import shlex
import statistics
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

import modal

from tools.ramjet import progress, sync, times, worker
from tools.ramjet.common import count, INTERRUPTED, repo_root
from tools.ramjet.lineage import Build, is_secret_env
from tools.ramjet.logger import bold, CONTINUED, dim, log, magenta, red, RING
from tools.ramjet.run import (
    CPU_CHOICES,
    gpu_count,
    gpu_name,
    GPUS,
    MEMORY_CHOICES,
    Resources,
)
from tools.testing.discover_tests import TESTS


T = TypeVar("T")


# A container's resources unless --cpu and --memory say otherwise: 8 cores and 32 GiB
# per GPU (or without one), giving ~35% lower $/test-hour on L4 than 4 cores / 16 GiB
CORES_PER_GPU = 8
MIB_PER_CORE = 4096
# What a container gives each concurrent test process: 5 processes fit comfortably in
# an L4's 23 GiB VRAM (~2.8 GiB/proc measured on test_ops) and 6 in 8 cores / 32 GiB.
# A process has THREADS threads at least, as in CI: with fewer, some tests' sums round
# differently
PROCESSES_PER_CORE = Fraction(3, 4)
PROCESS_MIB = 5 * 1024
PROCESS_GPU_GIB = 4
THREADS = 4
# Default safety ceilings on concurrent containers; shards are sized from the work
# (1 wave) and only grow/queue when a suite exceeds the ceiling
DEFAULT_GPU_CONTAINERS = 64
DEFAULT_CPU_CONTAINERS = 100
# The variables of yours that go to the containers, by how their names start:
# those that torch and its tests read, such as PYTORCH_TEST_WITH_SLOW and TORCH_LOGS
PASSED = ("PYTORCH_", "TORCH")
# The test files a call names at most, which one container collects
CALL_FILES = 32
# Wait for the warm collector to receive the first shards before scaling down
SCALEDOWN_SECONDS = 2
HANDOVER_SECONDS = 15
# Single-process shard sizing: size shards from the work (1 wave) keeping test body
# at least max(MIN_SHARD_SECONDS, START_OVERHEAD_RATIO * startup). When max_containers
# binds, let shards grow up to MAX_BOUND_SHARD_SECONDS in 1 wave before adding waves
MIN_SHARD_SECONDS = 90.0
MAX_BOUND_SHARD_SECONDS = 600.0
START_OVERHEAD_RATIO = 3.0
# Per-process startup inside run_test.py is ~half of --collect-only (which also
# prints every nodeid)
COLLECT_STARTUP_RATIO = 0.5
PREFETCH_TESTS_PER_FILE = 2_000  # ~50 files per ClickHouse query during prefetch
GPU_MEMORY_WARN_RATIO = 0.9
QUEUE_ITEMS = 5000  # what a Modal Queue holds at most: all there is, in one call
# A container's seconds per second of CI, and default startup cost when unmeasured
SLOWDOWN = 2.28
START_SECONDS = 5.4
# CI's mean for a test, for the tests of a file it has timed none of
GUESS_SECONDS = 0.3
# Single-file direct targets with at most this many tests run as one shard
# without querying ClickHouse for per-test times
DIRECT_NOSPLIT = 16
# Pytest flags that can filter or deselect tests, requiring collection
_FILTER_SHORT = ("-k", "-m", "-p")
_FILTER_LONG = (
    "--deselect",
    "--lf",
    "--last-failed",
    "--ff",
    "--failed-first",
    "--nf",
    "--new-first",
    "--sw",
    "--stepwise",
    "--stepwise-skip",
    "--sc",
    "--scs",
    "--rs",
    "--hw-classification",
    "--multigpu-min-gpus",
    "--shard-id",
    "--num-shards",
    "--nodeid-file",
    "--rerun-disabled-tests",
)
_PYTEST_PARAMETRIZE_MARKERS = (
    "mark.parametrize",
    "pytest_generate_tests",
    "pytest.fixture",
)
# A test's outcomes, as torchci's reports name them, with ramjet's own flaky: those
# that need no look, and those that fail a run, as does a test that did not run. The
# summary counts each, in this order
FINE = ("passed", "flaky", "xfailed", "skipped")
FAILED = ("failed", "error", "crashed", "timed_out", "xpassed")

Tests = list[tuple[str, float]]  # node ids, each with the seconds it should take
FileRun = tuple[str, float, list[str]]  # (file name, wall seconds, node ids)


@dataclass
class Prefetched:
    """Background ClickHouse query result started in parallel with container boot
    on a daemon thread so early exit never blocks."""

    done: threading.Event = field(default_factory=threading.Event)
    data: dict[str, times.Seconds] = field(default_factory=dict)

    def wait(self) -> dict[str, times.Seconds]:
        self.done.wait()
        return self.data


class Fleet(NamedTuple):
    collector: modal.Cls  # max_inputs=1: multi-batch collect and solo shards
    pool: modal.Cls  # max_inputs=procs: concurrent worker pool
    address: str


@dataclass
class Shard:
    """One single-process test shard assigned to a Modal pool."""

    seconds: float = 0.0  # estimated wall seconds (startup + test body)
    tests: dict[str, list[str]] = field(default_factory=dict)  # node ids, by file
    pool: str = "pool"  # "pool" or "solo"

    def nodeids(self) -> list[str]:
        return [nid for ids in self.tests.values() for nid in ids]

    @property
    def size(self) -> int:
        return sum(map(len, self.tests.values()))


@dataclass
class Found:
    """What the containers made of the files asked for."""

    # The tests asked for that run_test.py runs here, by file
    kept: dict[str, list[str]] = field(default_factory=dict)
    # Each file's tests marked @serialTest, kept or not
    serial: dict[str, set[str]] = field(default_factory=dict)
    # Measured collection time per file, used as real per-process startup cost
    starts: dict[str, float] = field(default_factory=dict)
    alone: set[str] = field(default_factory=set)  # the files run_test.py runs alone
    # The files that couldn't be collected, as test/<name>.py
    failed: list[str] = field(default_factory=list)


def names(paths: list[str]) -> dict[str, list[str]]:
    """run_test.py's name for each test file the paths cover, with what the paths
    ask of it: the file, for all its tests, or node ids in it. A path is a test
    file, a directory of them or a node id, from the directory you are in."""
    test_dir = repo_root() / "test"
    asked: dict[str, list[str]] = {}
    for path in paths:
        file, _, node = path.partition("::")
        target = Path(file).resolve()
        found: list[str] = []
        if target.is_dir() and not node and target.is_relative_to(test_dir):
            under = "" if target == test_dir else f"{target.relative_to(test_dir)}/"
            # TESTS also names C++ binaries and tests that have no file of their own
            found = [name for name in TESTS if name.startswith(under)]
            found = [name for name in found if (test_dir / f"{name}.py").is_file()]
        elif target.is_file() and target.is_relative_to(test_dir):
            name = target.relative_to(test_dir).with_suffix("").as_posix()
            found = [name] if name in TESTS else []
        if not found:
            log.error("%s is not a test file or directory that run_test.py runs", path)
            log.error("with pytest instead: python -m tools.ramjet run pytest %s", path)
            sys.exit(1)
        for name in found:
            file_id = f"test/{name}.py"
            asked.setdefault(name, []).append(f"{file_id}::{node}" if node else file_id)
    return asked


def prune_targets(targets: list[str]) -> list[str]:
    """Deduplicate targets and drop any target subsumed by a broader one
    (a file subsumes its classes/tests; a class subsumes its methods)."""
    unique = list(dict.fromkeys(targets))
    broader = tuple(f"{t}{mark}" for t in unique for mark in ("::", "["))
    return [t for t in unique if not t.startswith(broader)]


def is_qualified_test(nodeid: str) -> bool:
    """Whether nodeid names a single concrete test rather than a file or class:
    a parametrized id (contains '['), file::Class::test..., or a top-level
    file::test_... function."""
    base, bracket, _ = nodeid.partition("[")
    if bracket:
        return "::" in base
    parts = base.split("::")
    if len(parts) >= 3:
        return parts[-1].startswith("test")
    return len(parts) == 2 and parts[1].startswith("test_")


def filters_tests(pytest_args: list[str]) -> bool:
    """Whether pytest_args contains flags that can filter or deselect tests."""
    for arg in pytest_args:
        if arg.startswith(_FILTER_SHORT) and not arg.startswith("--"):
            return True
        if arg in _FILTER_LONG or any(arg.startswith(f"{f}=") for f in _FILTER_LONG):
            return True
    return False


def has_pytest_parametrize(name: str) -> bool:
    """Whether test/<name>.py or a conftest.py in its subdirectory uses pytest
    parametrization, which can expand an unbracketed test id into multiple items."""
    test_dir = repo_root() / "test"
    paths = [test_dir / f"{name}.py"]
    parent = paths[0].parent
    while parent != test_dir and parent.is_relative_to(test_dir):
        paths.append(parent / "conftest.py")
        parent = parent.parent
    for path in paths:
        with contextlib.suppress(OSError):
            text = path.read_text(errors="ignore")
            if any(marker in text for marker in _PYTEST_PARAMETRIZE_MARKERS):
                return True
    return False


def partition(
    names: Mapping[str, list[str]], pytest_args: list[str]
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Split asked targets into direct tests (fully qualified, skip collection)
    and files that need collection (whole files, classes, filtered runs, or
    unbracketed tests in pytest-parametrized files)."""
    filtered = filters_tests(pytest_args)
    direct: dict[str, list[str]] = {}
    to_collect: dict[str, list[str]] = {}
    for name, asked in names.items():
        pruned = prune_targets(asked)
        if (
            not filtered
            and pruned
            and all(is_qualified_test(nid) for nid in pruned)
            and (all("[" in nid for nid in pruned) or not has_pytest_parametrize(name))
        ):
            direct[name] = pruned
        else:
            to_collect[name] = pruned
    return direct, to_collect


def default_max_containers(gpu: str | None) -> int:
    return DEFAULT_GPU_CONTAINERS if gpu is not None else DEFAULT_CPU_CONTAINERS


@contextlib.contextmanager
def fleet(
    image: Build,
    commit: str,
    resources: Resources,
    ramjet_dir: Path,
    idle: int,
    env: dict[str, str],
    procs: int = 1,
    max_containers: int | None = None,
    collect_calls: int = 1,
) -> Iterator[Fleet]:
    """For the block, the Modal worker classes booting from the build image with
    bounded concurrency: a single-input collector/solo pool and a concurrent
    primary pool (@modal.concurrent(max_inputs=procs))."""
    changes = sync.diff(image.commit, commit)
    changed = [path for path, status in changes.items() if status != "D"]
    deleted = [path for path, status in changes.items() if status == "D"]
    cap = max_containers or default_max_containers(resources.gpu)
    # Default ceiling never throttles multi-batch collection; an explicit cap still applies
    solo_cap = cap if max_containers is not None else max(cap, collect_calls)
    with (
        tempfile.NamedTemporaryFile(dir=ramjet_dir, suffix=".tar") as tar,
        tempfile.NamedTemporaryFile("w", dir=ramjet_dir) as gone,
    ):
        if changed:  # given no paths, git archives the whole tree
            sync.archive(commit, changed, Path(tar.name))
        gone.write("\0".join(deleted))
        gone.flush()
        files = (
            modal.Image.from_id(image.image_id)
            # The layer Modal's builder adds: on the build image alone, which is a
            # sandbox's snapshot, a Function's container can't start
            .run_commands("true")
            # Mount only tools/ramjet's Python files, not all of tools/;
            # tools/__init__.py makes /root/tools a regular package so it beats
            # /pytorch/tools on sys.path (worker.environ strips PYTHONPATH for tests)
            .add_local_python_source("tools.ramjet")
            .add_local_file(
                str(repo_root() / "tools/__init__.py"), "/root/tools/__init__.py"
            )
            # Mounted as each container starts, so runs share the image
            .add_local_file(tar.name, worker.CHANGES)
            .add_local_file(gone.name, worker.DELETED)
        )
        app = modal.App("ramjet-test", include_source=False)
        common_opts = {
            "image": files,
            "scaledown_window": idle,
            "timeout": worker.CALL_SECONDS,
            "env": env,
            **resources._asdict(),
        }
        collector = app.cls(**common_opts, max_containers=solo_cap)(worker.SoloWorker)
        if procs > 1:
            pool_cls = modal.concurrent(max_inputs=procs)(worker.PoolWorker)
            pool = app.cls(**common_opts, max_containers=cap)(pool_cls)
        else:
            pool = collector
        stopped: KeyboardInterrupt | None = None
        with app.run():  # its containers stop when ramjet does, Ctrl-C included
            try:
                yield Fleet(collector, pool, app.get_dashboard_url())
            except KeyboardInterrupt as stop:
                stopped = stop
                raise
        if stopped:  # Modal ends its app on Ctrl-C, and then swallows it
            raise stopped


def collect(
    workers: modal.Cls,
    names: list[str],
    pytest_args: list[str],
    meter: progress.Meter,
    targets: Mapping[str, list[str]] | None = None,
) -> list[worker.Collected]:
    """Each test file's tests, in the order of names, but for the files of a call
    that Modal loses. A call names CALL_FILES files at most, for one container to
    collect, and the calls go out at once. Each gets files that follow each other
    in names: those of a directory import much the same, which their container
    then imports once. Meanwhile, show how far the files are: each container says
    on a queue which it has collected."""
    method = workers().collect
    calls = math.ceil(len(names) / CALL_FILES)
    cuts = [len(names) * call // calls for call in range(calls + 1)]
    shares = [names[start:end] for start, end in itertools.pairwise(cuts)]
    found: dict[str, worker.Collected] = {}
    state = progress.Collecting(meter, len(names), calls)
    with modal.Queue.ephemeral() as said:

        def ask() -> None:
            meter.told(method.get_current_stats().num_total_runners, "collecting")
            state.back.update(said.get_many(QUEUE_ITEMS, block=False))

        with progress.shown(state, ask):
            if targets:
                given: list[tuple[Any, ...]] = [
                    (
                        share,
                        pytest_args,
                        said.object_id,
                        {n: targets[n] for n in share if n in targets},
                    )
                    for share in shares
                ]
            else:
                given = [(share, pytest_args, said.object_id) for share in shares]
            options = {"order_outputs": False, "return_exceptions": True}
            try:
                for files in method.starmap(given, **options):
                    state.calls -= 1
                    if isinstance(files, Exception):
                        log.error("collecting failed:\n%r", files)
                        continue
                    for file in files:  # which the queue may not have said
                        found[file["name"]] = file
                        state.back.add(file["name"])
            except Exception as lost:
                log.error("collecting failed:\n%r", lost)
    return [found[name] for name in names if name in found]


def timed(
    kept: dict[str, list[str]],
    resources: Resources,
    prefetched: Prefetched | None = None,
) -> dict[str, Tests]:
    """Each test with the seconds it should take in a container: SLOWDOWN times CI's
    time for it on machines with the same GPUs, else on any machine, else the median
    of its file's tests."""
    files = {f"test/{name}.py": len(ids) for name, ids in kept.items()}
    device = GPUS[gpu_name(resources.gpu)].device_name if resources.gpu else ""
    gpus = gpu_count(resources.gpu)
    if prefetched is not None:
        ci = prefetched.wait()
        if not ci and len(files) > 1:
            # Prefetch guessed test counts per file; retry with exact counts
            ci = times.fetch(files, device, gpus)
    else:
        ci = times.fetch(files, device, gpus)
    same = guessed = 0
    estimates = {}
    for name, ids in kept.items():
        seconds = []  # CI's for each test, or None for one it has never run
        for nodeid in ids:
            here, anywhere = ci.get(nodeid, (None, None))
            seconds.append(anywhere if here is None else here)
            same += here is not None
        known = [s for s in seconds if s is not None]
        typical = statistics.median(known) if known else GUESS_SECONDS
        guessed += len(ids) - len(known)
        scaled = [SLOWDOWN * (typical if s is None else s) for s in seconds]
        estimates[name] = list(zip(ids, scaled))
    others = sum(files.values()) - same - guessed
    on = f"{gpus} x {device}" if gpus else "no GPU"
    sources = count(same, "test"), on, others, guessed
    log.debug("CI's times: %s with %s, %d on other machines, %d guessed", *sources)
    return estimates


def _lpt_pack(
    items: Sequence[T], weight: Callable[[T], float], bins: int
) -> list[tuple[float, list[T]]]:
    """Longest-Processing-Time-First bin packing into `bins` buckets."""
    loads = [0.0] * max(bins, 1)
    buckets: list[list[T]] = [[] for _ in loads]
    for item in sorted(items, key=weight, reverse=True):
        idx = loads.index(min(loads))
        loads[idx] += weight(item)
        buckets[idx].append(item)
    return [(load, bucket) for load, bucket in zip(loads, buckets) if bucket]


def _pack_file(name: str, tests: Tests, start: float, n: int) -> list[FileRun]:
    """Split a file's tests into `n` single-process runs using Longest-Processing-
    Time-First bin packing so slow tests spread across separate shards, while
    preserving collected order within each shard."""
    if not tests:
        return []
    n = max(1, min(n, len(tests)))
    if n == 1:
        return [(name, start + sum(s for _, s in tests), [nid for nid, _ in tests])]
    packed = _lpt_pack(list(enumerate(tests)), lambda item: item[1][1], n)
    return [
        (name, start + load, [nid for _, (nid, _) in sorted(bucket)])
        for load, bucket in packed
    ]


def _pack_pool(
    pool: str,
    items: dict[str, Tests],
    starts: Mapping[str, float],
    slots: int,
) -> list[Shard]:
    """Pack one pool's tests into single-process shards sized from the work (one
    shard per slot in one wave). Only when the container ceiling (`slots`) binds do
    shards grow up to MAX_BOUND_SHARD_SECONDS in 1 wave before splitting into extra
    waves."""
    if not items:
        return []
    slots = max(slots, 1)
    file_starts = {
        name: max(START_SECONDS, starts.get(name, START_SECONDS)) for name in items
    }
    file_bodies = {name: sum(s for _, s in tests) for name, tests in items.items()}
    # Work-sized natural shard count per file: body >= max(MIN, RATIO * startup)
    goals = {
        name: max(MIN_SHARD_SECONDS, START_OVERHEAD_RATIO * file_starts[name])
        for name in items
    }
    natural = {
        name: max(1, min(len(items[name]), round(file_bodies[name] / goals[name])))
        for name in items
    }
    big_files = [name for name in items if natural[name] > 1]
    small_wall = sum(file_starts[n] + file_bodies[n] for n in items if natural[n] == 1)
    small_est = math.ceil(small_wall / (MIN_SHARD_SECONDS + START_SECONDS))
    if sum(natural[n] for n in big_files) + small_est <= slots:
        # Under ceiling: run every natural shard in 1 wave
        counts = dict(natural)
        budget = slots
        pack_cap = MIN_SHARD_SECONDS + START_SECONDS
    else:
        # Ceiling binds: stay in 1 wave up to MAX_BOUND_SHARD_SECONDS before adding
        # waves, sizing every file directly from the target so small files never
        # starve big files and no splittable file exceeds MAX_BOUND_SHARD_SECONDS
        counts = dict.fromkeys(items, 1)
        total_work = sum(file_bodies[n] for n in big_files) + small_wall
        bound = MAX_BOUND_SHARD_SECONDS
        waves = max(1, math.ceil(total_work / (slots * bound)))
        budget = waves * slots
        target = min(max(total_work / budget, MIN_SHARD_SECONDS), bound)
        pack_cap = target + START_SECONDS
        small_bound = math.ceil(small_wall / pack_cap)
        min_n = {
            name: max(1, min(len(items[name]), math.ceil(file_bodies[name] / bound)))
            for name in big_files
        }
        raw = {name: file_bodies[name] / target for name in big_files}
        for name in big_files:
            counts[name] = max(min_n[name], min(natural[name], round(raw[name])))
        # Trim rounding excess past the wave boundary without exceeding max bound
        excess = sum(counts[n] for n in big_files) + small_bound - budget
        if excess > 0:
            trimmable = sorted(
                (n for n in big_files if counts[n] > min_n[n]),
                key=lambda n: raw[n] - int(raw[n]),
            )
            for name in trimmable[:excess]:
                counts[name] -= 1
    big_runs: list[FileRun] = []
    small_runs: list[FileRun] = []
    for name, tests in items.items():
        packed = _pack_file(name, tests, file_starts[name], counts[name])
        (big_runs if natural[name] > 1 else small_runs).extend(packed)
    grouped: list[list[FileRun]] = [[run] for run in big_runs]
    if small_runs:
        # Pack small files first-fit under pack_cap; if fragmentation overshoots the
        # remaining wave budget, pack them with LPT into that many bins (still capped
        # so no bin exceeds MAX_BOUND_SHARD_SECONDS + START_SECONDS)
        small_groups: list[list[FileRun]] = []
        for run in sorted(small_runs, key=lambda r: -r[1]):
            fit = next(
                (
                    group
                    for group in small_groups
                    if sum(other[1] for other in group) + run[1] <= pack_cap
                ),
                None,
            )
            if fit is None:
                small_groups.append([run])
            else:
                fit.append(run)
        small_budget = max(
            1,
            budget - len(big_runs),
            math.ceil(small_wall / (MAX_BOUND_SHARD_SECONDS + START_SECONDS)),
        )
        if len(small_groups) > small_budget:
            small_groups = [
                b for _, b in _lpt_pack(small_runs, lambda r: r[1], small_budget)
            ]
        grouped.extend(small_groups)
    shards = [
        Shard(
            sum(s for _, s, _ in group),
            {name: ids for name, _, ids in group},
            pool,
        )
        for group in grouped
    ]
    return sorted(shards, key=lambda shard: -shard.seconds)


def sharded(
    timed: dict[str, Tests],
    alone: Collection[str],
    serial: Mapping[str, set[str]],
    slots: int,
    *,
    starts: Mapping[str, float] | None = None,
    solo_slots: int = 1,
) -> list[Shard]:
    """Cut tests into single-process shards across pools:
    - 'solo': files in `alone` and tests marked @serialTest (isolated, max_inputs=1)
    - 'pool': everything else (primary concurrent pool, @modal.concurrent)
    """
    starts_map = starts or {}
    alone_set = set(alone)
    solo_items: dict[str, Tests] = {}
    pool_items: dict[str, Tests] = {}
    for name, tests in timed.items():
        if name in alone_set:
            solo_items[name] = tests
            continue
        ser = serial.get(name, set())
        for nid, seconds in tests:
            if nid in ser:
                solo_items.setdefault(name, []).append((nid, seconds))
            else:
                pool_items.setdefault(name, []).append((nid, seconds))
    planned = [
        *_pack_pool("pool", pool_items, starts_map, slots),
        *_pack_pool("solo", solo_items, starts_map, solo_slots),
    ]
    return sorted(planned, key=lambda shard: -shard.seconds)


def _pack_direct(items: Mapping[str, Tests], slots: int) -> list[Shard]:
    """Pack each direct (uncollected) file independently into solo shard(s) so
    separate files run in parallel and single-file shards keep narrow pytest
    targets, while staying isolated on SoloWorker in case of @serialTest or
    alone files."""
    shards: list[Shard] = []
    for name, tests in items.items():
        shards.extend(_pack_pool("solo", {name: tests}, {}, slots))
    return sorted(shards, key=lambda shard: -shard.seconds)


def gather(
    workers: modal.Cls,
    resources: Resources,
    names: dict[str, list[str]],
    pytest_args: list[str],
    meter: progress.Meter,
) -> Found:
    """What these containers make of the files asked for: each file's tests and
    how run_test.py runs it there."""
    on = resources.gpu or "a CPU container"
    log.debug("collecting %s on %s", count(len(names), "file"), on)
    scoped = {
        name: asked for name, asked in names.items() if asked != [f"test/{name}.py"]
    }
    files = collect(workers, list(names), pytest_args, meter, targets=scoped or None)
    back = {result["name"] for result in files}
    # Those of the calls Modal lost
    found = Found(failed=[f"test/{name}.py" for name in names if name not in back])
    skipped = 0  # files that run_test.py doesn't run in these containers
    for result in files:
        name, asked = result["name"], names[result["name"]]
        if not result["runs"]:
            log.debug("left out test/%s.py: run_test.py doesn't run it", name)
            skipped += 1
            continue
        took = result["seconds"], result["container"]
        log.debug("test/%s.py took %.1f s on container %s", name, *took)
        found.serial[name] = set(result["serial"])
        found.starts[name] = max(
            START_SECONDS, COLLECT_STARTUP_RATIO * float(result["seconds"])
        )
        if result["alone"]:
            found.alone.add(name)
        # A node id also asks for the tests under it and for its parametrizations
        under = tuple(f"{a}{mark}" for a in asked for mark in ("::", "["))
        for nodeid in result["ids"]:
            if nodeid in asked or nodeid.startswith(under):
                found.kept.setdefault(name, []).append(nodeid)
        if error := result["error"].rstrip():
            log.error("collecting test/%s.py failed:\n%s", name, error)
            found.failed.append(f"test/{name}.py")
    if not found.kept:  # otherwise plan says how many, with what it makes of them
        collected = len(names) - len(found.failed)
        log.info("found 0 tests in %s", count(collected, "file"))
    if skipped:
        some = count(skipped, "file")
        log.info("left out %s that run_test.py doesn't run on %s", some, on)
    return found


def roomier(resources: Resources, room: int) -> tuple[str, int]:
    """The --cpu and --memory to ask for, so that a container runs more of the test
    processes its GPU has room for, and how many it then runs: the cores that fit
    the nearest to as many and, if the memory is short of them, the least that fits
    them. Memory that came with the cores, as it does by default, follows them."""
    fits = {cpu: int(cpu * PROCESSES_PER_CORE) for cpu in CPU_CHOICES}
    cpu = max(min(fits, key=lambda cpu: abs(fits[cpu] - room)), resources.cpu)
    procs = min(fits[cpu], room)
    flags = [f"--cpu {cpu}"] if cpu > resources.cpu else []
    memory = resources.memory
    if memory == MIB_PER_CORE * resources.cpu:
        memory = MIB_PER_CORE * cpu
    if memory // PROCESS_MIB < procs:
        memory = next(m for m in MEMORY_CHOICES if m // PROCESS_MIB >= procs)
        flags.append(f"--memory {memory}")
    return " ".join(flags), procs


def at_once(resources: Resources, *, quiet: bool = False) -> int:
    """How many test processes a container runs at once: those that fit in its
    cores, in its memory and, with GPUs, in the memory of the first, which they all
    use. When that GPU has room for more of them, say what to ask for."""
    fit = {
        count(resources.cpu, "core"): int(resources.cpu * PROCESSES_PER_CORE),
        f"{resources.memory // 1024} GiB": resources.memory // PROCESS_MIB,
    }
    least = min(fit, key=fit.__getitem__)
    procs = max(fit[least], 1)
    said = [f"{n} in {what}" for what, n in fit.items()]
    if resources.gpu is not None:
        gpu = gpu_name(resources.gpu)
        gpu_memory = GPUS[gpu].memory_gib
        room = gpu_memory // PROCESS_GPU_GIB
        said.append(f"{room} in a GPU's {gpu_memory} GiB")
        flags, more = roomier(resources, room)
        if more > procs and not quiet:
            processes = f"{procs} test process{'' if procs == 1 else 'es'}"
            verb = "fits" if least == "1 core" else "fit"
            log.info("running %s at once: %s %s no more", processes, least, verb)
            log.info("%s fits %d with %s", gpu, more, flags, extra=CONTINUED)
        procs = max(min(procs, room), 1)
    if not quiet:
        log.debug("test processes that fit: %s", ", ".join(said))
    return procs


def priced(shards: list[Shard], rate: Decimal, procs: int = 1) -> Decimal:
    """About what the shards cost in dollars, accounting for concurrent slots per
    container."""
    pool_s = sum(s.seconds for s in shards if s.pool != "solo")
    solo_s = sum(s.seconds for s in shards if s.pool == "solo")
    return rate * Decimal(pool_s / max(procs, 1) + solo_s) / 3600


def wall_seconds(shards: list[Shard], cap: int, procs: int) -> int:
    """Estimated wall seconds across concurrent pool and solo slots (accounts for
    multiple waves when shards exceed cap * procs)."""
    if not shards:
        return 0

    def makespan(items: list[Shard], slots: int) -> float:
        return max(
            (load for load, _ in _lpt_pack(items, lambda s: s.seconds, slots)),
            default=0.0,
        )

    pool_s = [s for s in shards if s.pool != "solo"]
    solo_s = [s for s in shards if s.pool == "solo"]
    return round(max(makespan(pool_s, cap * max(procs, 1)), makespan(solo_s, cap)))


def _log_plan(shards: list[Shard], cap: int, procs: int, rate: Decimal) -> None:
    by_pool = Counter(s.pool for s in shards)
    log.debug(
        "planned %s (pool=%d, solo=%d) with up to %d containers x %d slots",
        count(len(shards), "shard"),
        by_pool["pool"],
        by_pool["solo"],
        cap,
        procs,
    )
    for number, shard in enumerate(shards, 1):
        sizes = count(shard.size, "test"), count(len(shard.tests), "file"), shard.pool
        log.debug(
            "shard %d, about %.0f s: %s of %s [%s]", number, shard.seconds, *sizes
        )
    total = count(sum(shard.size for shard in shards), "test")
    est = priced(shards, rate, procs)
    price = f"estimate {magenta(f'${est:.2f}')}"
    log.debug("%s", dim(" • ").join((total, count(len(shards), "shard"), price)))


def plan(
    found: Found,
    resources: Resources,
    rate: Decimal,
    procs: int,
    cap: int,
    prefetched: Prefetched,
    direct: Mapping[str, list[str]],
) -> list[Shard]:
    """Plan single-process shards across the bounded concurrent and solo pools
    using CI times and each file's measured collection time."""
    if found.kept:
        at_once(resources)
    all_tests = {**found.kept, **direct}
    estimates = timed(all_tests, resources, prefetched)
    collected_est = {name: estimates[name] for name in found.kept}
    direct_est = {name: estimates[name] for name in direct}
    collected_shards = (
        sharded(
            collected_est,
            found.alone,
            found.serial,
            cap * procs,
            starts=found.starts,
            solo_slots=cap,
        )
        if collected_est
        else []
    )
    shards = sorted(
        [*collected_shards, *_pack_direct(direct_est, cap)],
        key=lambda shard: -shard.seconds,
    )
    _log_plan(shards, cap, procs, rate)
    return shards


def run(
    fleet: Fleet,
    told: dict[str, Any],
    state: progress.Running,
) -> Iterator[worker.Ran | Exception]:
    """Dispatch shards across their Modal pools (concurrent pool and solo pool),
    yielding completed shards as they finish."""
    grouped: dict[str, list[tuple[Any, ...]]] = {"pool": [], "solo": []}
    with modal.Queue.ephemeral() as said:
        queue_id = said.object_id
        for number, shard in enumerate(state.shards, 1):
            pool = (
                "solo"
                if shard.pool == "solo" and fleet.pool is not fleet.collector
                else "pool"
            )
            grouped[pool].append((number, shard.tests, queue_id))

        active: list[tuple[str, Any, list[tuple[Any, ...]]]] = []
        if grouped["pool"]:
            active.append(("pool", fleet.pool().run, grouped["pool"]))
        if grouped["solo"]:
            active.append(("solo", fleet.collector().run, grouped["solo"]))

        def ask() -> None:
            total = sum(
                method.get_current_stats().num_total_runners for _, method, _ in active
            )
            state.meter.told(total, "running")
            for word in said.get_many(QUEUE_ITEMS, block=False):
                state.report(*word)

        def call_options(pool_name: str) -> dict[str, Any]:
            # Solo containers run 1 shard at a time (full GPU memory); pool
            # containers share the GPU across state.procs concurrent shards
            slots = 1 if pool_name == "solo" else state.procs
            kwargs = {**told, "slots": slots} if slots > 1 else told
            return {"kwargs": kwargs, "return_exceptions": True}

        with progress.shown(state, ask):
            if len(active) == 1:
                pool_name, method, calls = active[0]
                for item in method.starmap(
                    calls, order_outputs=False, **call_options(pool_name)
                ):
                    state.back.append(item)
                    yield item
                return
            results: stdlib_queue.Queue[worker.Ran | BaseException | None] = (
                stdlib_queue.Queue()
            )

            def pump(pool_name: str, method: Any, calls: list[tuple[Any, ...]]) -> None:
                try:
                    for item in method.starmap(
                        calls, order_outputs=False, **call_options(pool_name)
                    ):
                        results.put(item)
                except BaseException as error:
                    results.put(error)
                finally:
                    results.put(None)

            threads = [
                threading.Thread(
                    target=pump, args=(pool_name, method, calls), daemon=True
                )
                for pool_name, method, calls in active
            ]
            for thread in threads:
                thread.start()
            remaining = len(threads)
            while remaining:
                item = results.get()
                if item is None:
                    remaining -= 1
                    continue
                if isinstance(item, BaseException) and not isinstance(item, Exception):
                    raise item
                state.back.append(item)
                yield item
            for thread in threads:
                thread.join()


def outcomes(reports: dict[str, str], sent: list[str]) -> dict[str, tuple[str, str]]:
    """Each test sent to a shard, with its outcome and what its last failing run
    said, from torchci's reports: the outcome of its last run, flaky if that one
    passed after one that failed, and not_run without any."""
    keys = {worker.identity(nodeid): nodeid for nodeid in sent}
    runs: dict[str, list[tuple[int, int, str, str]]] = {}
    for report in reports.values():
        for line in report.split("\n"):  # splitlines also breaks inside strings
            try:
                run = json.loads(line)
            except ValueError:  # empty, or torn as its process died
                continue
            key = run.get("file"), run.get("suite"), run.get("case_name")
            if run["type"] == "run" and key in keys:
                when = run["started_at"], run["rerun_number"]
                attempt = *when, run["outcome"], run["outcome_summary"]
                runs.setdefault(keys[key], []).append(attempt)
    verdicts = {}
    for nodeid in sent:
        attempts = sorted(runs.get(nodeid, []))
        failures = [said for *_, outcome, said in attempts if outcome in FAILED]
        outcome = attempts[-1][2] if attempts else "not_run"
        if outcome == "passed" and failures:
            outcome = "flaky"
        said = failures[-1] if failures else attempts[-1][3] if attempts else ""
        verdicts[nodeid] = outcome, said
    return verdicts


def beyond(used: dict[int, float], asked: float, unit: str, option: str) -> None:
    """Warn of the shards that used more than a container asks for, which Modal
    bills, and gives only while the machine has it to spare."""
    over = {number: most for number, most in used.items() if most > asked}
    if over:
        shards, worst = count(len(over), "shard"), max(over, key=over.__getitem__)
        log.warning("%s used more than a container's %g %s", shards, asked, unit)
        most = worst, over[worst], unit.partition(" ")[0], option
        log.warning("shard %d the most, %.1f %s: see %s", *most, extra=CONTINUED)


def tallied(
    verdicts: dict[str, tuple[str, str]], logs: dict[str, str | None]
) -> dict[str, Any]:
    """How a run's tests ended, for its document: how many in each state, each that
    fails the run with the first line of what its last failing run said and the
    file that has its shard's output, and those that were flaky. logs has the
    tests that count, in the shards' order, each with that file: None for a shard
    that didn't come back."""
    states = {nodeid: verdicts[nodeid][0] for nodeid in logs}
    counts = Counter(states.values())
    failures = [
        {
            "nodeid": nodeid,
            "outcome": state,
            "message": verdicts[nodeid][1].partition("\n")[0],
            "log": logs[nodeid],
        }
        for nodeid, state in states.items()
        if state in FAILED or state == "not_run"
    ]
    return {
        "outcomes": {state: counts[state] for state in (*FINE, *FAILED, "not_run")},
        "failures": failures,
        "flaky": [nodeid for nodeid, state in states.items() if state == "flaky"],
    }


def print_result(
    meter: progress.Meter, code: int, tests: int, rest: dict[str, Any]
) -> None:
    """Write what a run of test comes to on stdout, as one JSON document: its exit
    code, how many tests it has, the seconds it took and the dollars it has billed
    so far, then the rest."""
    now = time.monotonic()
    head = {"exit_code": code, "tests": tests, "seconds": round(now - meter.began)}
    billed = float(round(meter.dollars(now), 2))
    print(json.dumps({**head, "cost_usd": billed, **rest}, indent=2), flush=True)


def execute(
    workers: Fleet,
    shards: list[Shard],
    told: dict[str, Any],
    directory: Path,
    meter: progress.Meter,
    resources: Resources,
    uncollected: list[str],
    max_containers: int = 0,
    procs: int = 1,
) -> int:
    """Run the shards, logging each failure as its shard finishes, with every shard's
    output and reports kept in the directory. Write the run's document to stdout,
    which has each test that failed or didn't run and the files in uncollected,
    and return the exit code: 1 if there is one of either."""
    (directory / "reports").mkdir(parents=True)
    state = progress.Running(meter, shards, max_containers=max_containers, procs=procs)
    containers: set[str] = set()
    cores: dict[int, float] = {}  # per-shard CPU cores used, by shard number
    memory: dict[int, float] = {}  # peak container RAM in GiB
    gpu_memory: dict[int, float] = {}  # peak container GPU memory in GiB
    verdicts: dict[str, tuple[str, str]] = {}
    stopped: KeyboardInterrupt | None = None
    try:
        for ran in run(workers, told, state):
            if isinstance(ran, Exception):  # which doesn't say whose shard it was
                log.error("Modal lost a shard: %r", ran)
                continue
            number, code = ran["shard"], ran["code"]
            ended = number, ran["seconds"], ran["container"], code
            log.debug("shard %d took %.0f s on container %s: exit code %s", *ended)
            cores[number], memory[number] = ran["cores"], ran["memory"] / 1024
            if ran["gpu_memory"]:
                gpu_memory[number] = ran["gpu_memory"] / 1024
            used = number, ran["cores"], ran["memory"], ran["gpu_memory"]
            log.debug("shard %d used %.1f cores, %d MiB, and %d MiB of a GPU", *used)
            containers.add(ran["container"])
            raw_output = gzip.decompress(ran["output"])
            output = directory / f"shard-{number}.log"
            output.write_bytes(raw_output)
            for name, report in ran["reports"].items():
                (directory / "reports" / name).write_text(report)
            found = outcomes(ran["reports"], shards[number - 1].nodeids())
            for nodeid, (outcome, said) in found.items():
                if outcome in FAILED:
                    # The run's first failure rings the bell: you may be elsewhere
                    ring = None if state.failed else RING
                    log.error("failed: %s", nodeid, extra=ring)
                    log.error("  %s", said.partition("\n")[0])
                    state.failed += 1
                elif outcome == "flaky":
                    log.warning("flaky: %s", nodeid)
            if missing := sum(outcome == "not_run" for outcome, _ in found.values()):
                gave_up = f"stopped after {worker.GIVE_UP_SECONDS // 60} min"
                how = gave_up if code is None else f"exited {code}"
                lost = number, how, count(missing, "test"), output
                log.error("shard %d %s: %s didn't run, see %s", *lost)
                for line in raw_output.decode(errors="replace").splitlines():
                    if (idx := line.find("ERROR: not found:")) >= 0:
                        log.error("  %s", line[idx:])
                state.failed += missing
            verdicts.update(found)  # last: a shard counts once all of this is done
    except KeyboardInterrupt as stop:  # the summary of the shards that count follows
        stopped = stop
    logs: dict[str, str | None] = {}  # each test that counts: its shard's output
    for number, shard in enumerate(shards, 1):
        output = directory / f"shard-{number}.log"
        back = str(output) if output.exists() else None
        for nodeid in shard.nodeids():
            if stopped and nodeid not in verdicts:  # its shard was still to come
                continue
            verdicts.setdefault(nodeid, ("not_run", ""))
            logs[nodeid] = back
    result = tallied(verdicts, logs)
    failed = result["failures"] or uncollected
    code = INTERRUPTED if stopped else 1 if failed else 0
    places = {
        "not_collected": uncollected,
        "logs": str(directory),
        "modal": workers.address,
    }
    # Before the summary, which is the last a run writes, wherever stdout goes
    print_result(meter, code, len(verdicts), {**result, **places})
    if stopped:
        total = sum(shard.size for shard in shards)
        left = f"{total - len(verdicts):,}", count(total, "test")
        log.warning("stopped by Ctrl-C: %s of %s did not run", *left)
    beyond(cores, resources.cpu, "cores", "--cpu")
    beyond(memory, resources.memory / 1024, "GiB of memory", "--memory")
    if resources.gpu is not None and gpu_memory:
        gpu_gib = GPUS[gpu_name(resources.gpu)].memory_gib
        beyond(
            gpu_memory,
            round(gpu_gib * GPU_MEMORY_WARN_RATIO, 1),
            "GiB of GPU memory",
            "--cpu",
        )
    now, used = time.monotonic(), containers | set(state.containers)
    log.debug("on %s: %s", meter.named(len(used)), meter.where())
    tests, took = count(len(verdicts), "test"), progress.span(now - meter.began)
    words = magenta(meter.cost(now)), dim("for"), bold(tests), dim("in"), took
    ring = None if stopped else RING  # the run's end rings the bell as well
    log.info("%s%s", " ".join(words), dim(":") if verdicts else "", extra=ring)
    tally = Counter(outcome for outcome, _ in verdicts.values())
    counts = {o: f"{n:,} {o.replace('_', ' ')}" for o, n in tally.items()}
    # Under it the states that need no look, then in red those that fail the run
    fine = [counts[o] for o in FINE if o in counts]
    bad = [red(counts[o].upper()) for o in (*FAILED, "not_run") if o in counts]
    for states in filter(None, (fine, bad)):
        log.info("%s", dim(" • ").join(states), extra=CONTINUED)
    for name, where in (("Logs", directory), ("Modal", workers.address)):
        log.info("%s", dim(str(where)), extra={**CONTINUED, "margin": name})
    if stopped:
        raise stopped
    return code


def _print_list(
    meter: progress.Meter,
    code: int,
    shards: list[Shard],
    failed: list[str],
    address: str | None,
    cap: int,
    procs: int,
    rate: Decimal,
) -> None:
    listed = [
        {"seconds": round(shard.seconds), "pool": shard.pool, "tests": shard.nodeids()}
        for shard in shards
    ]
    longest = wall_seconds(shards, cap, procs)
    cost = float(round(priced(shards, rate, procs), 2))
    estimate = {"seconds": longest, "cost_usd": cost}
    places = {"not_collected": failed, "modal": address}
    total = sum(shard.size for shard in shards)
    print_result(meter, code, total, {"estimate": estimate, "shards": listed, **places})


def run_tests(
    image: Build,
    commit: str,
    resources: Resources,
    names: dict[str, list[str]],
    pytest_args: list[str],
    ramjet_dir: Path,
    environ: Mapping[str, str],
    listing: bool,
    rate: Decimal,
    built: Decimal,
    *,
    max_containers: int | None = None,
) -> int:
    """Run the tests asked for across bounded Modal pools, or list the shards."""
    idle = SCALEDOWN_SECONDS if listing else HANDOVER_SECONDS
    env = {
        name: environ[name]
        for name in sorted(environ)
        if name.startswith(PASSED) and not is_secret_env(name)
    }
    if env:
        pairs = (f"{name}={shlex.quote(value)}" for name, value in env.items())
        log.info("passing %s", " ".join(pairs))
    direct, to_collect = partition(names, pytest_args)
    if direct:
        n_direct = sum(map(len, direct.values()))
        log.debug(
            "skipping collection for %s of %s",
            count(n_direct, "test"),
            count(len(direct), "file"),
        )
    procs = at_once(resources, quiet=True)
    cap = max_containers or default_max_containers(resources.gpu)
    with contextlib.ExitStack() as stack:
        active_fleet: Fleet | None = None
        if not to_collect:
            # Fast path: every target is a fully qualified test, so skip collection
            # completely (and skip booting Modal altogether for --list)
            meter = progress.Meter(resources.gpu, rate, built)
            needs_times = listing or any(
                len(ids) > DIRECT_NOSPLIT for ids in direct.values()
            )
            estimates = (
                timed(direct, resources)
                if needs_times
                else {
                    name: [(nid, SLOWDOWN * GUESS_SECONDS) for nid in ids]
                    for name, ids in direct.items()
                }
            )
            shards = _pack_direct(estimates, cap)
            procs, failed, code = 1, [], 0
            _log_plan(shards, cap, procs, rate)
        else:
            collect_calls = max(1, math.ceil(len(to_collect) / CALL_FILES))
            # Query ClickHouse test times on a daemon thread in parallel with
            # container boot and collection so early exit never blocks on it
            prefetched = Prefetched()
            device = GPUS[gpu_name(resources.gpu)].device_name if resources.gpu else ""
            gpus = gpu_count(resources.gpu)

            def _prefetch() -> None:
                try:
                    prefetch_files = {
                        f"test/{name}.py": PREFETCH_TESTS_PER_FILE
                        for name in to_collect
                    } | {f"test/{name}.py": len(ids) for name, ids in direct.items()}
                    prefetched.data = times.fetch(prefetch_files, device, gpus)
                finally:
                    prefetched.done.set()

            threading.Thread(
                target=_prefetch, name="ramjet-prefetch", daemon=True
            ).start()
            started_fleet = stack.enter_context(
                fleet(
                    image,
                    commit,
                    resources,
                    ramjet_dir,
                    idle,
                    env,
                    procs=procs,
                    max_containers=max_containers,
                    collect_calls=collect_calls,
                )
            )
            active_fleet = started_fleet
            meter = progress.Meter(resources.gpu, rate, built)
            # Single-batch collection runs on the main pool so the warm container
            # immediately serves the first shards with zero extra cold-start wait
            collect_workers = (
                started_fleet.pool
                if len(to_collect) <= CALL_FILES
                else started_fleet.collector
            )
            found = gather(collect_workers, resources, to_collect, pytest_args, meter)
            failed = found.failed
            code = 1 if failed else 0
            shards = (
                plan(found, resources, rate, procs, cap, prefetched, direct)
                if (found.kept or direct)
                else []
            )
        address = active_fleet.address if active_fleet is not None else None
        if listing:
            _print_list(meter, code, shards, failed, address, cap, procs, rate)
            return code
        if not shards:  # a run without tests has no directory
            places = {"not_collected": failed, "logs": None, "modal": address}
            print_result(meter, code, 0, {**tallied({}, {}), **places})
            return code
        if active_fleet is None:
            cap = min(cap, len(shards))
            run_fleet = stack.enter_context(
                fleet(
                    image,
                    commit,
                    resources,
                    ramjet_dir,
                    idle,
                    env,
                    procs=1,
                    max_containers=cap,
                )
            )
        else:
            run_fleet = active_fleet
        directory = ramjet_dir / time.strftime("test-%Y%m%d-%H%M%S")
        # Single-process per Modal call; Modal handles concurrency via max_inputs
        threads = max(resources.cpu // procs, THREADS)
        told = {"args": pytest_args, "threads": threads}
        return execute(
            run_fleet,
            shards,
            told,
            directory,
            meter,
            resources,
            failed,
            max_containers=cap,
            procs=procs,
        )
