# Owner(s): ["module: devx"]

import contextlib
import getpass
import gzip
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest import mock

from torch.testing._internal.common_utils import (
    HardwareClassification,
    run_tests,
    skipIfWindows,
    TestCase,
)


REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from tools.ramjet import collect, common, inputs, lineage, logger, sync, times


HAS_MODAL = importlib.util.find_spec("modal") is not None
if HAS_MODAL:
    import tools.ramjet.__main__ as cli
    from tools.ramjet import build, progress, run, test, worker

sys.path.remove(str(REPO_ROOT))

GIT_ENV = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_AUTHOR_NAME": "ramjet",
    "GIT_AUTHOR_EMAIL": "ramjet@example.com",
    "GIT_COMMITTER_NAME": "ramjet",
    "GIT_COMMITTER_EMAIL": "ramjet@example.com",
}
RATES = {
    "cpu_hour_cost": Decimal("0.0473"),
    "cpu_hour_cost_sandbox": Decimal("0.1419"),
    "mem_gib_hour_cost": Decimal("0.008"),
    "mem_gib_hour_cost_sandbox": Decimal("0.024"),
    "gpu_hour_cost_l4": Decimal("0.80"),
    "gpu_hour_cost_a10g": Decimal("1.10"),
    "gpu_hour_cost_a100_40gb": Decimal("2.10"),
    "gpu_hour_cost_a100_80gb": Decimal("2.50"),
    "gpu_hour_cost_b200": Decimal("6.25"),
    "gpu_hour_cost_h100": Decimal("3.95"),
    "gpu_hour_cost_rtx6000": Decimal("3.03"),
}
APP = "https://modal.com/id/ap-1"  # @lint-ignore: no app has this address
CMAKE_LISTS = """\
cmake_minimum_required(VERSION 3.18)
project(demo C)
add_library(demo demo.c)
"""
# Stands in for a test file: what collect reads is what its launcher prints, and
# what ramjet's serial plugin writes of the tests marked @serialTest: the second
# test (whose parametrization records its launch arguments and PYTHONPATH), plus
# an uncollected serial test id that Found.serial still records
TEST_FILE = """\
import os
import sys

print("Running 2 items in this shard")
print("test/test_file.py::TestFile::test_first")
launched = [*sys.argv[1:], os.environ.get("PYTHONPATH", "no PYTHONPATH")]
marked = launched.pop(5).removeprefix("--ramjet-serial=")
second = "test/test_file.py::TestFile::test_second"
print(f"{second}[{' '.join(launched)}]")
with open(marked, "w") as file:
    file.write(f"{second}[{' '.join(launched)}]\\n{second}[two]")
"""
# Stands in for the ci-metrics wrapper: in a directory outside the repository, it
# keeps each query it is sent, and it answers all of them with the same rows. The
# queries come at once and the shell's printf writes a line at a time, so each is
# added to the others in one write
WRAPPER = """\
#!/bin/sh
for query; do :; done
printf '%s\\n' "$query" > {0}/query.$$
cat {0}/query.$$ >> {0}/queries
cat {0}/rows.json
"""
# Stands in for a test file: its test's name is how it runs, which is the same in a
# process of its own and in a fork of collect.py's, where common_utils is imported
# before the file runs
HOW = """\
import os
import sys

import torch.testing._internal.common_utils as common_utils

main = sys.modules["__main__"]
how = [__name__, sys.argv[0], sys.argv[1]]
how += [os.path.relpath(path) for path in (__file__, sys.path[0])]
how += [str(vars(main) is globals()), str(common_utils.__main__ is main)]
print("test/test_how.py::" + " ".join(how))
"""
# A test file with tests marked @serialTest, as pytest sees them
MARKED = """\
import pytest


@pytest.mark.serial
def test_alone(): ...


def test_plain(): ...


class TestClass:
    @pytest.mark.serial
    def test_alone(self): ...
"""
# Stands in for a test file that sets the environment before it imports what reads
# it: its test's name is what common_utils read
ENV = """\
import os

os.environ["PYTORCH_TEST_WITH_SLOW"] = "1"
from torch.testing._internal import common_utils

print(f"test/test_env.py::slow tests {common_utils.TEST_WITH_SLOW}")
"""
# Stands in for run_test.py in a container: its report says how it was launched, with
# how many test processes at once and how many threads each, and the test process it
# leaves behind outlives it unless its whole session is ended.
# As torchci does while tests run, it leaves a report with a line for a run that
# ended and one still being written, and the tests in flight: one of this shard and
# one of another. And it says which test files it starts and finishes
RUN_TEST = """\
import json
import os
import subprocess
import sys
import time
from pathlib import Path

options = dict(arg.split("=", 1) for arg in sys.argv[1:] if "=" in arg)
launched = {"argv": sys.argv[1:], "cwd": os.getcwd()}
launched["PYTHONPATH"] = os.environ.get("PYTHONPATH")
sizes = ("_RUN_EVERYTHING_IN_SERIAL", "_NUM_THREADS", "NUM_PARALLEL_PROCS")
launched["sized"] = {k: v for k, v in os.environ.items() if k.endswith(sizes)}
launched["ids"] = Path(options["--nodeid-file"]).read_text()
launched["child"] = subprocess.Popen(["sleep", "600"]).pid
reports = Path(options["--save-torchci-reports"])
reports.mkdir()
(reports / "test_a-1.report.jsonl").write_text(json.dumps(launched))
test = {"file": "test/test_a.py", "suite": "A"}
ended = json.dumps({"type": "run", **test, "case_name": "test_one"})
(reports / "test_a-2.report.jsonl").write_text(ended + "\\n" + ended[:9])
three = {"file": "test/nn/test_b.py", "suite": "B", "case_name": "test_three"}
flights = [("a", reports, {**test, "case_name": "test_two"})]
for key, where, flying in [*flights, ("nn/b", reports.parent / "other", three)]:
    cache = Path(".pytest_cache/v/cache/stepcurrent", key)
    cache.mkdir(parents=True, exist_ok=True)
    flight = {"path": f"{where}/a.jsonl", "test": flying}
    (cache / "report_inflight").write_text(json.dumps(flight))
said = ["Running parallel tests on 1 processes", "Running test_a 1/1"]
said += ["Running nn/test_b 1/1", "Finished nn/test_b 1/1"]
for line in said:
    print(f"{line} ... [2026-11-11 17:04:43][7.5]", file=sys.stderr, flush=True)
print("ran", flush=True)
time.sleep(600 if "--hang" in sys.argv else 0.5)
sys.exit(3)
"""


def run_line(nodeid: str, outcome: str, said: str = "", at: int = 0) -> str:
    """A line of a torchci report: one run of a test, at a time, and what it said."""
    path, bracket, parameters = nodeid.partition("[")  # which may hold a :: too
    file, *classes, case = path.split("::")
    case += bracket + parameters
    test = {"file": file, "suite": classes[-1] if classes else "", "case_name": case}
    told = {"outcome": outcome, "outcome_summary": said, "started_at": at}
    return json.dumps({"type": "run", **test, **told, "rerun_number": 0})


def plain(text: str) -> str:
    """What a terminal shows of the text, without the styles it names."""
    return re.sub(r"\033\[[\d;]*m", "", text)


def shows(written: str) -> list[str]:
    """The rows a terminal shows once this is written to it: it follows the newlines
    and the control sequences that move or erase, and takes no notice of the rest."""
    rows, at, column = [""], 0, 0
    for token in re.findall(r"\033\[\??[\d;]*[A-Za-z]|\033\][^\a]*\a|[\s\S]", written):
        if token == "\n":
            at, column = at + 1, 0
            rows += [""] * (at + 1 - len(rows))
        elif token == "\r":
            column = 0
        elif token.startswith("\033[") and token.endswith("A"):
            at -= int(token[2:-1])
        elif token == "\033[K":
            rows[at] = rows[at][:column]
        elif token == "\033[J":
            rows[at:] = [rows[at][:column]]
        elif not token.startswith("\033"):
            rows[at] = rows[at][:column].ljust(column) + token + rows[at][column + 1 :]
            column += 1
    return rows


def told(queue: Any) -> list[Any]:
    """What a container has put on its queue, which stands in for Modal's, since the
    last look."""
    put = queue.from_id.return_value.put
    said = [call.args[0] for call in put.call_args_list]
    put.reset_mock()
    return said


def wait_for(test: unittest.TestCase, logs: Any, message: str) -> None:
    """Wait for another thread to log a message, given as a regular expression."""
    deadline = time.monotonic() + 60
    while not any(re.fullmatch(message, r.getMessage()) for r in logs.records):
        test.assertLess(time.monotonic(), deadline, f"never logged: {message}")
        time.sleep(0.01)


@contextlib.contextmanager
def exits(test: unittest.TestCase, error: str) -> Iterator[None]:
    """The block logs the error and exits, as ramjet does on every failure."""
    with test.assertLogs("ramjet", "ERROR") as logs, test.assertRaises(SystemExit):
        yield
    test.assertIn(error, "\n".join(logs.output))


def files(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): path.read_text()
        for path in root.rglob("*")
        if path.is_file() and ".git" not in path.parts
    }


class LocalRunner:
    """Stands in for a runner sandbox: its /pytorch is a local directory, and it
    shares your filesystem, so files copied in are already there."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.filesystem = self

    def copy_from_local(self, local_path: str, remote_path: str) -> None:
        pass

    def exec(self, *args: str, workdir: str, text: bool = True) -> Any:
        cwd = self.root / Path(workdir).relative_to("/pytorch")
        pipe = subprocess.PIPE  # like a sandbox's process, its output is there to read
        return subprocess.Popen(args, cwd=cwd, stdout=pipe, stderr=pipe, text=text)


@skipIfWindows(msg="ramjet runs on Linux and macOS")
class TestRepo(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def setUp(self) -> None:
        super().setUp()
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.tmp = Path(scratch.name)
        patcher = mock.patch.dict(os.environ, GIT_ENV)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.repo = self.tmp / "repo"
        self.repo.mkdir()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.repo)
        common.repo_root.cache_clear()  # each test has its own repo
        self.addCleanup(common.repo_root.cache_clear)
        common.git("init", "-q", "-b", "main")
        for path in ["kept.py", "edited.py", "deleted.py", "module"]:
            self.write(path, f"{path}\n")
        common.git("add", "--all")
        common.git("commit", "-q", "-m", "base")
        self.base = common.git("rev-parse", "HEAD")

    def write(self, path: str, text: str) -> None:
        (self.repo / path).parent.mkdir(parents=True, exist_ok=True)
        (self.repo / path).write_text(text)

    def answer(self, rows: list[list[Any]]) -> None:
        """Have CI's times be these rows: a test, its seconds here and anywhere."""
        self.write(times.WRAPPER, WRAPPER.format(self.tmp))
        (self.repo / times.WRAPPER).chmod(0o755)
        (self.tmp / "rows.json").write_text(json.dumps({"rows": rows}))

    def edit(self) -> None:
        self.write("edited.py", "edited\n")
        self.write("new dir/new file.py", "added\n")
        (self.repo / "deleted.py").unlink()
        (self.repo / "module").unlink()
        self.write("module/__init__.py", "now a package\n")

    def test_snapshot_tree(self) -> None:
        index = Path(common.git("rev-parse", "--git-path", "index"))
        before = index.read_bytes()
        self.edit()
        commit = sync.snapshot_tree()
        self.assertEqual(index.read_bytes(), before)
        self.assertEqual(common.git("rev-parse", "HEAD"), self.base)
        self.assertEqual(common.git("rev-parse", f"{commit}^"), self.base)
        self.assertEqual(common.git("show", f"{commit}:new dir/new file.py"), "added")
        changes = {
            "deleted.py": "D",
            "edited.py": "M",
            "module": "D",
            "module/__init__.py": "A",
            "new dir/new file.py": "A",
        }
        self.assertEqual(sync.diff(self.base, commit), changes)
        self.assertEqual(sync.diff(commit, commit), {})

    def test_ramjet_dir(self) -> None:
        with mock.patch.object(tempfile, "tempdir", str(self.tmp)):
            path = common.ramjet_dir()
            user_dir = self.tmp / f"ramjet-{getpass.getuser()}"
            self.assertEqual(path.parent, user_dir)
            self.assertRegex(path.name, r"^repo-[0-9a-f]{8}$")
            self.assertEqual(user_dir.stat().st_mode & 0o777, 0o700)
            self.assertEqual(common.ramjet_dir(), path)
            with mock.patch("os.getuid", return_value=os.getuid() + 1):
                with exits(self, "another user"):
                    common.ramjet_dir()

    def test_merge_base(self) -> None:
        common.git("remote", "add", "origin", "https://github.com/someone/pytorch.git")
        with exits(self, "no git remote"):
            sync.merge_base("HEAD")
        common.git("remote", "add", "upstream", "git@github.com:pytorch/pytorch.git")
        common.git("update-ref", "refs/remotes/upstream/main", self.base)
        self.write("edited.py", "a local commit\n")
        common.git("commit", "-q", "-am", "local")
        self.edit()
        self.assertEqual(sync.merge_base(sync.snapshot_tree()), self.base)

    def test_bundle_reaches_a_partial_clone(self) -> None:
        # Like the builder's clone of pytorch/pytorch: it has the base, but no blobs
        builder = self.tmp / "builder"
        common.git("config", "uploadpack.allowFilter", "true")
        clone = ["clone", "-q", "--filter=blob:none", "--no-checkout"]
        common.git(*clone, self.repo.as_uri(), str(builder))
        self.edit()
        commit = sync.snapshot_tree()
        bundle = sync.bundle(commit, self.base, self.tmp)
        os.chdir(builder)
        common.git("fetch", "-q", str(bundle), "refs/worktree/ramjet")
        common.git("checkout", "-q", "--force", "--detach", "FETCH_HEAD")
        self.assertEqual(files(builder), files(self.repo))

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_image_for(self) -> None:
        clones: list[bool] = []
        usage = build.Usage(180.0 * build.BUILDER_CORES, 180.0 * build.BUILDER_GIB)

        def fake_build(
            *args: Any, clone: bool, **kwargs: Any
        ) -> tuple[str, build.Usage]:
            clones.append(clone)
            args[3].write_text("lib.cpp\n")  # the inputs, as the builder exports them
            return f"im-{len(clones)}", usage

        ci_image = build.CIImage("ci:a", python="3.11")
        for patcher in [
            mock.patch.object(build, "ci_images", return_value={"13.2": ci_image}),
            mock.patch.object(build, "toolchain"),
            mock.patch.object(build, "build", side_effect=fake_build),
            mock.patch.object(build, "load_shared", return_value=build.Shared(None)),
            mock.patch.object(build, "save_shared"),
            mock.patch.object(sync, "merge_base", return_value=self.base),
            mock.patch.object(cli.modal.Image, "from_id"),
        ]:
            patcher.start()
            self.addCleanup(patcher.stop)

        def image_for(
            days_later: float = 0, python: str | None = None
        ) -> tuple[lineage.Build, build.Usage]:
            now = time.time() + days_later * 24 * 3600
            date = f"{now:.0f} +0000"  # git's clock too, which dates the snapshot
            env = {"GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date}
            with mock.patch.dict(os.environ, env):
                with mock.patch.object(cli.time, "time", return_value=now):
                    commit = sync.snapshot_tree()
                    return cli.image_for(commit, self.tmp, "13.2", python, {})

        self.write("lib.cpp", "int a;\n")
        first, used = image_for()
        self.assertEqual((first.image_id, clones, used), ("im-1", [True], usage))
        self.write("edited.py", "a Python edit\n")
        kept = [self.tmp / "lineage.json", *self.tmp.glob("*.inputs")]
        for path in kept:
            os.utime(path, (0, 0))  # old enough for a cleaner of /tmp to delete
        self.assertEqual(
            image_for(), (first, build.Usage())
        )  # no build: no builder ran
        self.assertEqual([path.stat().st_mtime > 0 for path in kept], [True, True])
        self.write("lib.cpp", "int b;\n")
        self.write(".ci/docker/README.md", "a new CI image tag\n")  # same lineage
        self.assertEqual((image_for()[0].image_id, clones), ("im-2", [True, False]))
        self.assertEqual(image_for(days_later=1)[0].image_id, "im-2")
        self.assertEqual(image_for(days_later=25.1)[0].image_id, "im-3")  # renewed
        self.assertEqual(image_for(days_later=60)[0].image_id, "im-4")  # expired
        self.assertEqual(image_for(days_later=60, python="3.11")[0].image_id, "im-4")
        self.assertEqual(image_for(days_later=60, python="3.13")[0].image_id, "im-5")
        self.assertEqual(clones, [True, False, False, True, True])

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_image_for_shared_base(self) -> None:
        calls: list[dict[str, Any]] = []
        shared_store: dict[str, tuple[lineage.Build, str]] = {}
        saved_keys: list[str] = []
        usage = build.Usage(120.0 * build.BUILDER_CORES, 120.0 * build.BUILDER_GIB)

        def fake_build(
            start: Any,
            bundle: Path | None,
            config: dict[str, str],
            inputs: Path,
            clone: bool,
            **kwargs: Any,
        ) -> tuple[str, build.Usage]:
            calls.append({"bundle": bundle, "clone": clone, **kwargs})
            inputs.write_text("aten/lib.cpp\n")
            return f"im-{len(calls)}", usage

        def fake_save(key: str, built: lineage.Build, inputs: Path) -> None:
            saved_keys.append(built.image_id)
            shared_store[key] = (built, inputs.read_text())

        def fake_load(key: str, now: float) -> build.Shared:
            return build.Shared(shared_store.get(key))

        ci_image = build.CIImage("ci:a", python="3.11")
        for patcher in [
            mock.patch.object(build, "ci_images", return_value={"13.2": ci_image}),
            mock.patch.object(build, "toolchain"),
            mock.patch.object(build, "build", side_effect=fake_build),
            mock.patch.object(build, "load_shared", side_effect=fake_load),
            mock.patch.object(build, "save_shared", side_effect=fake_save),
            mock.patch.object(sync, "merge_base", return_value=self.base),
            mock.patch.object(cli.modal.Image, "from_id"),
        ]:
            patcher.start()
            self.addCleanup(patcher.stop)

        # Python-only edit builds clean merge_base and shares it across the workspace
        self.write("test/test_foo.py", "def test_ok(): pass\n")
        commit = sync.snapshot_tree()
        dir1, dir2 = self.tmp / "wt1", self.tmp / "wt2"
        dir1.mkdir()
        dir2.mkdir()
        built1, used1 = cli.image_for(commit, dir1, "13.2", None, {})
        self.assertEqual(
            (built1.image_id, built1.commit, used1), ("im-1", self.base, usage)
        )
        self.assertIsNone(calls[0]["bundle"])
        self.assertTrue(calls[0]["clone"])
        self.assertEqual(saved_keys, ["im-1"])

        # Second worktree with Python-only changes reuses the shared base with zero
        # build and does not pin it into local lineage.json
        built2, used2 = cli.image_for(commit, dir2, "13.2", None, {})
        self.assertEqual((built2.image_id, used2), ("im-1", build.Usage()))
        self.assertEqual(len(calls), 1)
        self.assertFalse((dir2 / "lineage.json").exists())

        # Shared base ahead of this clone starts incrementally from it and does NOT
        # overwrite the newer shared base with an older commit
        dir3 = self.tmp / "wt3"
        dir3.mkdir()
        for k in list(shared_store):
            shared_store[k] = (
                lineage.Build("im-remote", "0" * 40, time.time()),
                "aten/lib.cpp\n",
            )
        built3, used3 = cli.image_for(commit, dir3, "13.2", None, {})
        self.assertEqual((built3.image_id, used3), ("im-2", usage))
        self.assertFalse(calls[1]["clone"])
        self.assertEqual(calls[1]["ensure_commit"], self.base)
        self.assertEqual(saved_keys, ["im-1"])

        # Transient Volume read error does NOT overwrite the shared base
        dir4 = self.tmp / "wt4"
        dir4.mkdir()
        with mock.patch.object(
            build, "load_shared", return_value=build.Shared(None, ok=False)
        ):
            cli.image_for(commit, dir4, "13.2", None, {})
        self.assertEqual(saved_keys, ["im-1"])

    def test_snapshot_tree_refuses_secret_files(self) -> None:
        for name in ["id_rsa", "cert.pem", "credentials.json", ".netrc"]:
            with self.subTest(secret=name):
                path = self.repo / name
                path.write_text("secret\n")
                try:
                    with exits(self, "refusing to sync untracked secret"):
                        sync.snapshot_tree()
                finally:
                    path.unlink()

    def test_secret_env_filtered(self) -> None:
        env = {
            "BUILD_TEST": "0",
            "USE_CUDA": "1",
            "BUILD_API_KEY": "secret",
            "USE_SECRET_TOKEN": "secret",
            "PYTORCH_TESTING_DEVICE_ONLY_FOR_KEY": "cuda",
            "TORCH_COMPILE_CACHE_KEY_TAG": "v1",
            "PYTORCHBOT_TOKEN": "secret",
            "TORCH_TCPSTORE_TLS_KEY": "secret",
        }
        self.assertEqual(
            lineage.build_config(env), {"BUILD_TEST": "0", "USE_CUDA": "1"}
        )
        self.assertFalse(lineage.is_secret_env("PYTORCH_TESTING_DEVICE_ONLY_FOR_KEY"))
        self.assertFalse(lineage.is_secret_env("TORCH_COMPILE_CACHE_KEY_TAG"))
        self.assertTrue(lineage.is_secret_env("PYTORCHBOT_TOKEN"))
        self.assertTrue(lineage.is_secret_env("TORCH_TCPSTORE_TLS_KEY"))

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_sync_files(self) -> None:
        runner = self.tmp / "runner"
        runner.mkdir()
        sync.archive(self.base, ["."], self.tmp / "base.tar")
        subprocess.run(["tar", "-xf", self.tmp / "base.tar"], cwd=runner, check=True)
        self.edit()
        commit = sync.snapshot_tree()
        run.sync_files(LocalRunner(runner), self.base, commit, self.tmp)
        self.assertEqual(files(runner), files(self.repo))

    def test_times(self) -> None:
        files = {"test/test_a.py": 3, "test/it's.py": 2}
        with self.assertLogs("ramjet", "WARNING") as logs:  # no wrapper to run
            self.assertEqual(times.fetch(files, "NVIDIA L4", 1), {})
        self.assertIn("no test times from CI:\n", logs.output[0])
        failing = "#!/bin/sh\necho gh: not logged in >&2\necho gcx.error\nexit 1\n"
        self.write(times.WRAPPER, failing)
        (self.repo / times.WRAPPER).chmod(0o755)
        with self.assertLogs("ramjet", "WARNING") as logs:
            self.assertEqual(times.fetch(files, "NVIDIA L4", 1), {})
        message = "no test times from CI:\ngh: not logged in\ngcx.error"
        self.assertEqual(logs.records[0].getMessage(), message)
        one, two = "test/test_a.py::A::test_one", "test/test_a.py::test_two"
        self.answer([[one, 1.5, 2.0], [two, None, 0.25]])
        fetched = times.fetch(files, "NVIDIA L4", 1)
        self.assertEqual(fetched, {one: (1.5, 2.0), two: (None, 0.25)})
        query = (self.tmp / "queries").read_text()
        self.assertIn("e.device_name = 'NVIDIA L4' AND e.device_count = 1", query)
        self.assertIn("t.file IN ('test/test_a.py', 'test/it\\'s.py')", query)
        with mock.patch.object(times, "BATCH", 4):  # a query for each file, then
            times.fetch(files, "", 0)
        queries = (self.tmp / "queries").read_text().split("SELECT")[2:]
        self.assertEqual(len(queries), 2)
        self.assertIn("e.device_name = '' AND e.device_count = 0", queries[0])
        (self.tmp / "rows.json").write_text('{"rows": null}')  # CI ran none of them
        with self.assertNoLogs("ramjet", "WARNING"):
            self.assertEqual(times.fetch(files, "NVIDIA L4", 1), {})

    def _setup_modal_test(
        self,
        allows: dict[str, Any],
        local_collect: Any,
        local_run: Any,
        env: dict[str, str] | None = None,
    ) -> tuple[Path, Any, mock.MagicMock, mock.MagicMock, mock.MagicMock, Any]:
        """Set up a local mock Modal harness backed by a container directory."""
        container = self.tmp / "container"
        sync.archive(self.base, ["."], self.tmp / "base.tar")

        def boot() -> None:
            shutil.rmtree(container, ignore_errors=True)
            container.mkdir()
            subprocess.run(
                ["tar", "-xf", self.tmp / "base.tar"], cwd=container, check=True
            )

        modal = mock.MagicMock()
        modal.App.return_value.get_dashboard_url.return_value = APP
        image = modal.Image.from_id.return_value.run_commands.return_value.add_local_python_source.return_value

        def add_local_file(local: str, remote: str) -> Any:
            if remote != "/root/tools/__init__.py":
                shutil.copyfile(local, remote)
            return image

        image.add_local_file.side_effect = add_local_file
        workers = modal.App.return_value.cls.return_value.return_value
        workers.return_value.collect.starmap = local_collect
        workers.return_value.run.starmap = local_run
        for method in (workers.return_value.collect, workers.return_value.run):
            method.get_current_stats.return_value.num_total_runners = 1
        queue = modal.Queue.ephemeral.return_value.__enter__.return_value
        queue.get_many.return_value = []

        def join_prefetch() -> None:
            for thread in threading.enumerate():
                if thread.name == "ramjet-prefetch":
                    thread.join(timeout=5)

        self.addCleanup(join_prefetch)
        fetch_patcher = mock.patch.object(times, "fetch", wraps=times.fetch)
        fetch_mock = fetch_patcher.start()
        self.addCleanup(fetch_patcher.stop)
        patchers: list[Any] = [
            mock.patch.object(test, "modal", modal),
            mock.patch.object(worker.modal, "Queue"),
            mock.patch.object(worker, "ROOT", str(container)),
            mock.patch.object(worker, "CHANGES", str(self.tmp / "changes.tar")),
            mock.patch.object(worker, "DELETED", str(self.tmp / "deleted")),
            mock.patch.object(worker, "allows", return_value=allows),
            mock.patch.object(worker, "fetch_disabled", return_value=True),
        ]
        if env:
            patchers.append(mock.patch.dict(os.environ, env))
        for patcher in patchers:
            patcher.start()
            self.addCleanup(patcher.stop)
        return container, boot, modal, image, workers, (queue, fetch_mock)

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_run_tests(self) -> None:
        self.edit()
        self.write("test/test_file.py", TEST_FILE)
        self.write("test/test_broken.py", "raise ImportError('no such module')\n")
        plugins = f"-p {worker.SERIAL}"
        launched = f"--use-pytest --collect-only --import-slow-tests {plugins}"
        launched += " --pytest-single-test test_file.py::TestFile::test_second"
        launched += " -k second -v"
        second = "test/test_file.py::TestFile::test_second"
        nodeid = f"{second}[{launched} --verbosity=-1 no PYTHONPATH]"
        self.answer([[nodeid, 2.0, 3.0]])
        commit = sync.snapshot_tree()

        asked: list[list[str]] = []
        nothing = gzip.compress(b"")

        def local_collect(calls: Any, **options: Any) -> Any:
            unordered = {"order_outputs": False, "return_exceptions": True}
            self.assertEqual(options, unordered)
            for call in calls:
                named, pytest_args, told, *rest = call
                targets = rest[0] if rest else None
                self.assertIs(told, queue.object_id)
                started = worker.Worker()  # this process stands in for the container
                started.sync()
                asked.append(named)
                yield started.collect(named, pytest_args, told, targets)

        def local_starmap(calls: Any, **options: Any) -> Any:
            args = ["-k", "second", "-v"]
            self.assertEqual(options["kwargs"], {"args": args, "threads": test.THREADS})
            for number, tests, started in calls:  # each test passes
                self.assertIs(started, queue.object_id)
                self.assertEqual(tests, {"test_file": [nodeid]})
                ids = [nodeid for group in tests.values() for nodeid in group]
                report = "\n".join(run_line(nodeid, "passed") for nodeid in ids)
                done = {"shard": number, "code": 0, "seconds": 9.0, "container": "ta-2"}
                said = {"reports": {"a.jsonl": report}, "output": nothing}
                used = {"cores": 2.0, "memory": 4096, "gpu_memory": 1024}
                yield {**done, **said, **used}

        modal_sets = {"PYTHONPATH": "/pkg/:/root/", "MODAL_TASK_ID": "ta-1"}
        allows = {"alone": ["test_other"], "runs": ["test_file", "test_broken"]}
        container, boot, modal, image, workers, (queue, _) = self._setup_modal_test(
            allows, local_collect, local_starmap, env=modal_sets
        )
        boot()

        build_image = lineage.Build("im-1", self.base, taken=0.0)
        sizes = (test.CORES_PER_GPU, test.MIB_PER_CORE)
        resources = run.resources("L4", 2, None, *sizes)
        names = {
            "test_file": ["test/test_file.py::TestFile::test_second"],
            "test_broken": ["test/test_broken.py"],
            "test_elsewhere": ["test/test_elsewhere.py"],  # not run in the container
        }
        work = (build_image, commit, resources, names, ["-k", "second", "-v"])
        args = (*work, self.tmp, {"PATH": "/bin"})  # none of yours for a container
        # What a container bills an hour, and the dollars the run's build billed
        rate, built = Decimal("3.60"), Decimal("1.25")
        with self.assertLogs(test.log, "DEBUG") as logs:
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(test.run_tests(*args, True, rate, built), 1)
        self.assertEqual(asked, [list(names)])  # one call names every file
        # Bounded collector + CPU-only pool registered on the App
        options = {
            "image": image,
            "timeout": worker.CALL_SECONDS,
            "gpu": "L4",
            "cpu": 2,
            "memory": 8192,
            "env": {},
            "scaledown_window": test.SCALEDOWN_SECONDS,
            "max_containers": test.DEFAULT_GPU_CONTAINERS,
        }
        self.assertEqual(modal.App.return_value.cls.call_args_list[0].kwargs, options)
        # CI took 2 s for the test on an L4, which is the machine it was asked about
        seconds = round(test.START_SECONDS + 2 * test.SLOWDOWN)
        # The list's document: the shards, with about how long the longest takes and
        # what they cost, at $3.60 an hour. Listing billed the build's $1.25 and its
        # own container
        document = json.loads(stdout.getvalue())
        self.assertLessEqual(document.pop("seconds"), 1)
        self.assertAlmostEqual(document.pop("cost_usd"), 1.25, delta=0.05)
        uncollected = {"not_collected": ["test/test_broken.py"]}
        listed = {
            "exit_code": 1,
            "tests": 1,
            "estimate": {"seconds": seconds, "cost_usd": 0.01},
            "shards": [{"seconds": seconds, "pool": "solo", "tests": [nodeid]}],
            **uncollected,
            "modal": APP,
        }
        self.assertEqual(document, listed)
        self.assertEqual(list(document), list(listed))  # in this order
        messages = [record.getMessage() for record in logs.records]
        self.assertIn("collecting 3 files on L4", messages)
        self.assertTrue(
            any(m.endswith("estimate \033[35m$0.01\033[0m") for m in messages)
        )
        query = (self.tmp / "queries").read_text()
        self.assertIn("e.device_name = 'NVIDIA L4' AND e.device_count = 1", query)
        self.assertIn("'test/test_file.py'", query)
        self.assertEqual(files(container), files(self.repo))  # synced first
        # Without --list the shard runs: the files that couldn't be collected still fail
        boot()
        with self.assertLogs(test.log, "INFO") as logs:
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(test.run_tests(*args, False, rate, built), 1)
        messages = [plain(record.getMessage()) for record in logs.records]
        (kept,) = self.tmp.glob("test-*")
        # The run's document: no test failed, but a file couldn't be collected
        document = json.loads(stdout.getvalue())
        self.assertLessEqual(document.pop("seconds"), 1)
        self.assertAlmostEqual(document.pop("cost_usd"), 1.25, delta=0.05)
        states = dict.fromkeys((*test.FINE, *test.FAILED, "not_run"), 0)
        tests = {"outcomes": {**states, "passed": 1}, "failures": [], "flaky": []}
        places = {"logs": str(kept), "modal": APP}
        ended = {"exit_code": 1, "tests": 1, **tests, **uncollected, **places}
        self.assertEqual(document, ended)
        # The price is the run's: the build's $1.25 and what the container billed
        self.assertRegex(messages[-4], r"^\$1\.2\d for 1 test in \d+ s:$")
        self.assertEqual(messages[-3:], ["1 passed", str(kept), APP])
        saved = sorted(str(path.relative_to(kept)) for path in kept.rglob("*"))
        self.assertEqual(saved, ["reports", "reports/a.jsonl", "shard-1.log"])
        # Collector is registered as SoloWorker with bounded max_containers
        modal.App.return_value.cls.return_value.assert_any_call(worker.SoloWorker)
        # With no test to run there is nothing to plan: the files are counted. Of
        # your variables, the containers get those that torch and its tests read
        none = {"test_file": ["test/test_file.py::TestNone"]}
        passed = {"TORCH_LOGS": "+dynamo, guards", "PYTORCH_TEST_WITH_SLOW": "1"}
        others = {"PATH": "/bin", "CUDA_LAUNCH_BLOCKING": "1", "MY_TORCH": "1"}
        empty = (build_image, commit, resources, none, [], self.tmp, passed | others)
        boot()
        with self.assertLogs(test.log, "INFO") as logs:
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(test.run_tests(*empty, True, rate, built), 0)
        logged = [record.getMessage() for record in logs.records]
        passing = "passing PYTORCH_TEST_WITH_SLOW=1 TORCH_LOGS='+dynamo, guards'"
        self.assertEqual(logged, [passing, "found 0 tests in 1 file"])
        # The list's document has no shard then
        document = json.loads(stdout.getvalue())
        none = {"estimate": {"seconds": 0, "cost_usd": 0.0}, "shards": []}
        listed = {"exit_code": 0, "tests": 0, **none, "not_collected": [], "modal": APP}
        self.assertLessEqual(document.pop("seconds"), 1)
        self.assertAlmostEqual(document.pop("cost_usd"), 1.25, delta=0.05)
        self.assertEqual(document, listed)
        listing = {**options, "env": passed, "scaledown_window": test.SCALEDOWN_SECONDS}
        modal.App.return_value.cls.assert_any_call(**listing)
        # ... and a run still writes its document, without a directory of logs
        boot()
        with self.assertLogs(test.log, "INFO"):
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(test.run_tests(*empty, False, rate, built), 0)
        document = json.loads(stdout.getvalue())
        self.assertLessEqual(document.pop("seconds"), 1)
        self.assertAlmostEqual(document.pop("cost_usd"), 1.25, delta=0.05)
        places = {"not_collected": [], "logs": None, "modal": APP}
        tests = {"outcomes": states, "failures": [], "flaky": []}
        ended = {"exit_code": 0, "tests": 0, **tests, **places}
        self.assertEqual(document, ended)
        self.assertEqual(list(document), list(ended))  # as a run with tests has them
        # If Modal loses the call, no file is collected
        lost = ConnectionError("container lost")
        workers.return_value.collect.starmap = mock.Mock(side_effect=lost)
        with self.assertLogs(test.log, "INFO") as logs:
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(test.run_tests(*args, True, rate, built), 1)
        logged = [record.getMessage() for record in logs.records]
        gone = [f"collecting failed:\n{lost!r}", "found 0 tests in 0 files"]
        self.assertEqual(logged, gone)
        # ... and the document names each
        document = json.loads(stdout.getvalue())
        self.assertEqual(document["exit_code"], 1)
        self.assertEqual(document["not_collected"], [f"test/{n}.py" for n in names])
        # Modal ends its app on Ctrl-C and swallows it: the Ctrl-C goes on all the same
        modal.App.return_value.run.return_value.__exit__.return_value = True
        stopped = mock.Mock(side_effect=KeyboardInterrupt)
        workers.return_value.collect.starmap = stopped
        with self.assertLogs(test.log, "DEBUG"), self.assertRaises(KeyboardInterrupt):
            test.run_tests(*args, False, rate, built)

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    def test_run_tests_direct_and_mixed(self) -> None:
        self.write(
            "test/test_direct.py", "class TestD:\n    def test_one(self): pass\n"
        )
        self.write(
            "test/test_direct_b.py", "class TestB:\n    def test_two(self): pass\n"
        )
        self.write(
            "test/test_scoped.py",
            "import sys\n"
            "items = [\n"
            "    'test/test_scoped.py::TestCls::test_a',\n"
            "    'test/test_scoped.py::TestOther::test_b',\n"
            "]\n"
            "targets = [\n"
            "    sys.argv[i + 1]\n"
            "    for i, a in enumerate(sys.argv)\n"
            "    if a == '--pytest-single-test' and i + 1 < len(sys.argv)\n"
            "]\n"
            "if not targets:\n"
            "    for item in items:\n"
            "        print(item)\n"
            "else:\n"
            "    matched = []\n"
            "    for t in targets:\n"
            "        full = f'test/{t}'\n"
            "        hits = [x for x in items if x == full or x.startswith(f'{full}::')]\n"
            "        if not hits:\n"
            "            print(f'collecting ... ERROR: not found: /pytorch/{full}', file=sys.stderr)\n"
            "            sys.exit(4)\n"
            "        matched.extend(hits)\n"
            "    for item in matched:\n"
            "        print(item)\n",
        )
        self.write("test/test_full.py", "print('test/test_full.py::TestF::test_x')\n")
        direct_a = "test/test_direct.py::TestD::test_one"
        direct_b = "test/test_direct_b.py::TestB::test_two"
        scoped_a = "test/test_scoped.py::TestCls::test_a"
        full_x = "test/test_full.py::TestF::test_x"
        self.answer([[direct_a, 3.0, 3.0], [scoped_a, 1.0, 1.0], [full_x, 2.0, 2.0]])
        commit = sync.snapshot_tree()

        collect_calls: list[tuple[list[str], Any]] = []
        run_calls: list[tuple[int, dict[str, list[str]]]] = []
        nothing = gzip.compress(b"")

        def local_collect(calls: Any, **options: Any) -> Any:
            for call in calls:
                named, pytest_args, told, *rest = call
                targets = rest[0] if rest else None
                collect_calls.append((named, targets))
                started = worker.Worker()
                started.sync()
                yield started.collect(named, pytest_args, told, targets)

        def local_run(calls: Any, **options: Any) -> Any:
            for number, tests, started in calls:
                run_calls.append((number, tests))
                ids = [nid for group in tests.values() for nid in group]
                report = "\n".join(run_line(nid, "passed") for nid in ids)
                yield {
                    "shard": number,
                    "code": 0,
                    "seconds": 2.0,
                    "container": "ta-1",
                    "reports": {f"{number}.jsonl": report},
                    "output": nothing,
                    "cores": 1.0,
                    "memory": 1024,
                    "gpu_memory": 512,
                }

        allows = {
            "alone": [],
            "runs": ["test_direct", "test_direct_b", "test_scoped", "test_full"],
        }
        _, boot, modal, _, _, (_, fetch_mock) = self._setup_modal_test(
            allows, local_collect, local_run
        )

        build_image = lineage.Build("im-1", self.base, taken=0.0)
        sizes = (test.CORES_PER_GPU, test.MIB_PER_CORE)
        resources = run.resources("L4", 8, None, *sizes)
        rate, built = Decimal("3.60"), Decimal("0.00")

        def run_case(
            targets: dict[str, list[str]],
            *,
            args: list[str] | None = None,
            listing: bool = False,
            subdir: str | None = None,
        ) -> tuple[int, dict[str, Any], list[str]]:
            collect_calls.clear()
            run_calls.clear()
            if subdir is not None:
                boot()
                work_dir = self.tmp / subdir
                work_dir.mkdir()
            else:
                work_dir = self.tmp
            with (
                self.assertLogs(test.log, "DEBUG") as logs,
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                code = test.run_tests(
                    build_image,
                    commit,
                    resources,
                    targets,
                    args or [],
                    work_dir,
                    {},
                    listing,
                    rate,
                    built,
                )
            return code, json.loads(out.getvalue()), logs.output

        # 1. All-direct --list: zero Modal calls, queries CI times for estimate
        code, doc, _ = run_case({"test_direct": [direct_a]}, listing=True)
        self.assertEqual(code, 0)
        modal.App.assert_not_called()
        fetch_mock.assert_called_once()
        self.assertEqual(doc["modal"], None)
        self.assertEqual(doc["tests"], 1)
        self.assertEqual(doc["shards"][0]["tests"], [direct_a])
        self.assertEqual(doc["shards"][0]["pool"], "solo")

        # 2. All-direct run (2 files, non-filter pytest_args): skips collection
        # and skips ClickHouse, runs each file as its own solo shard on SoloWorker
        fetch_mock.reset_mock()
        two_direct = {"test_direct": [direct_a], "test_direct_b": [direct_b]}
        code, doc, _ = run_case(two_direct, args=["-s", "-v"], subdir="run_direct")
        self.assertEqual(code, 0)
        self.assertEqual(collect_calls, [])
        fetch_mock.assert_not_called()
        self.assertEqual(len(run_calls), 2)
        self.assertEqual(
            sorted(list(tests.keys()) for _, tests in run_calls),
            [["test_direct"], ["test_direct_b"]],
        )
        # Only SoloWorker registered (procs=1, max_containers=2)
        self.assertEqual(modal.App.return_value.cls.call_count, 1)
        self.assertEqual(
            modal.App.return_value.cls.call_args.kwargs["max_containers"], 2
        )
        self.assertEqual(doc["outcomes"]["passed"], 2)

        # 3. Mixed: direct test + scoped class + full file
        mixed = {
            "test_direct": [direct_a],
            "test_scoped": ["test/test_scoped.py::TestCls"],
            "test_full": ["test/test_full.py"],
        }
        code, doc, _ = run_case(mixed, subdir="run_mixed")
        self.assertEqual(code, 0)
        # Only test_scoped (with scoped target) and test_full (no target) collected
        self.assertEqual(
            collect_calls,
            [
                (
                    ["test_scoped", "test_full"],
                    {"test_scoped": ["test/test_scoped.py::TestCls"]},
                )
            ],
        )
        self.assertEqual(doc["tests"], 3)
        self.assertEqual(doc["outcomes"]["passed"], 3)

        # 4. Mixed where a missing scoped class fails collection (pytest exit 4):
        # direct test still runs and passes, while the missing class fails the run loudly
        missing_cls = {
            "test_direct": [direct_a],
            "test_scoped": ["test/test_scoped.py::TestMissing"],
        }
        code, doc, log_lines = run_case(missing_cls, subdir="run_missing")
        self.assertEqual(code, 1)
        self.assertEqual(
            collect_calls,
            [(["test_scoped"], {"test_scoped": ["test/test_scoped.py::TestMissing"]})],
        )
        self.assertEqual(doc["not_collected"], ["test/test_scoped.py"])
        self.assertEqual(doc["tests"], 1)
        self.assertEqual(doc["outcomes"]["passed"], 1)
        self.assertTrue(any("ERROR: not found:" in line for line in log_lines))

        # 5. Scoped collection with one valid and one missing class in the same file:
        # collect_file retries without --pytest-single-test so TestCls still collects
        # and runs, while the missing class still fails the run loudly
        partial_cls = {
            "test_scoped": [
                "test/test_scoped.py::TestCls",
                "test/test_scoped.py::TestMissing",
            ],
        }
        code, doc, log_lines = run_case(partial_cls, subdir="run_partial")
        self.assertEqual(code, 1)
        self.assertEqual(doc["not_collected"], ["test/test_scoped.py"])
        self.assertEqual(doc["tests"], 1)
        self.assertEqual(doc["outcomes"]["passed"], 1)
        self.assertTrue(any("ERROR: not found:" in line for line in log_lines))

    @unittest.skipUnless(HAS_MODAL, "needs modal")
    @unittest.skipUnless(shutil.which("setsid"), "needs util-linux's setsid")
    def test_execute(self) -> None:
        (self.repo / "sub").mkdir()
        script = 'printf %s "$1" > out; echo to stdout; echo to stderr >&2; exit 3'
        command = ["sh", "-c", script, "sh", "a b"]
        said = io.TextIOWrapper(io.BytesIO())
        with mock.patch.object(run, "PID_FILE", str(self.tmp / "pid")):
            with mock.patch.object(sys, "stdout", said):
                self.assertEqual(run.execute(LocalRunner(self.repo), command, "sub"), 3)
        self.assertEqual((self.repo / "sub/out").read_text(), "a b")  # as given
        # Both of its streams, whole and in the order it wrote them
        self.assertEqual(said.buffer.getvalue(), b"to stdout\nto stderr\n")
        self.assertRegex((self.tmp / "pid").read_text(), r"^\d+\n$")


class TestLineage(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_build_config(self) -> None:
        environ = {
            "BUILD_TEST": "0",
            "CMAKE_PREFIX_PATH": "/opt/conda",
            "CUDA_PATH": "/usr/local/cuda",
            "DEBUG": "1",
            "MAX_JOBS": "8",
            "TORCH_CUDA_ARCH_LIST": "9.0",
            "USE_CUDA": "1",
        }
        names = ["BUILD_TEST", "DEBUG", "TORCH_CUDA_ARCH_LIST", "USE_CUDA"]
        self.assertEqual(lineage.build_config(environ), {n: environ[n] for n in names})

    def test_key(self) -> None:
        config = {"USE_CUDA": "1", "DEBUG": "1"}
        key = lineage.key("ci-image:a", config)
        self.assertEqual(key, lineage.key("ci-image:a", dict(reversed(config.items()))))
        self.assertNotEqual(key, lineage.key("ci-image:b", config))
        self.assertNotEqual(key, lineage.key("ci-image:a", {"USE_CUDA": "1"}))

    def test_usable_and_due(self) -> None:
        build = lineage.Build("im-1", "abc", taken=0.0)
        self.assertIsNone(lineage.usable(None, 0.0))
        self.assertIs(lineage.usable(build, lineage.EXPIRES_AFTER - 1), build)
        self.assertIsNone(lineage.usable(build, lineage.EXPIRES_AFTER))
        self.assertFalse(lineage.due(build, lineage.RENEW_AFTER))
        self.assertTrue(lineage.due(build, lineage.RENEW_AFTER + 1))

    def test_read_by_build(self) -> None:
        read = frozenset({"aten/src/ATen/native/Linear.cpp", "torchgen/gen.py"})
        cases = [
            ("torch/nn/modules/linear.py", "M", False),
            ("test/test_new.py", "A", False),
            ("torch/csrc/README.md", "M", False),
            ("aten/src/ATen/native/Linear.cpp", "M", True),
            ("torchgen/gen.py", "D", True),
            ("torch/csrc/new.cpp", "A", True),
            ("caffe2/CMakeLists.txt", "M", True),
            ("cmake/Modules/FindFoo.cmake", "M", True),
            ("setup.py", "M", True),
            (".ci/docker/ci_commit_pins/triton.txt", "M", True),  # a Triton pin bump
            ("third_party/fbgemm", "M", True),  # a submodule bump
            ("torch/_native/ops.py", "M", True),
        ]
        for path, status, builds in cases:
            with self.subTest(path=path, status=status):
                found = lineage.read_by_build({path: status}, read)
                self.assertEqual(found, [path] if builds else [])
        changes = {
            "setup.py": "M",
            "torch/nn/functional.py": "M",
            "aten/src/ATen/native/Linear.cpp": "M",
        }
        found = lineage.read_by_build(changes, read)
        self.assertEqual(found, ["setup.py", "aten/src/ATen/native/Linear.cpp"])

    def test_load_and_save(self) -> None:
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch, "lineage.json")
            self.assertEqual(lineage.load(path), {})
            builds = {"key": lineage.Build("im-1", "abc", 1.5)}
            lineage.save(path, builds)
            self.assertEqual(lineage.load(path), builds)


@skipIfWindows(msg="ramjet runs on Linux and macOS")
@unittest.skipUnless(shutil.which("cmake") and shutil.which("ninja"), "needs CMake")
class TestInputs(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_build_inputs(self) -> None:
        sources = {
            "CMakeLists.txt": CMAKE_LISTS,
            "demo.c": '#include "demo.h"\nint demo(void) { return DEMO; }\n',
            "demo.h": "#define DEMO 1\n",
        }
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch).resolve()
            for name, text in sources.items():
                (root / name).write_text(text)
            build = root / "build"
            cmake = ["cmake", "-G", "Ninja", "-S", root, "-B", build]
            subprocess.run(cmake, check=True, capture_output=True)
            subprocess.run(["ninja", "-C", build], check=True, capture_output=True)
            self.assertEqual(inputs.build_inputs(str(root)), sorted(sources))


@unittest.skipUnless(HAS_MODAL, "needs modal")
class TestRun(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_resources(self) -> None:
        self.assertEqual(run.resources(None, None, None), (None, 8, 65536))
        self.assertEqual(run.resources("H100:2", None, None), ("H100:2", 16, 131072))
        self.assertEqual(run.resources("B200:8", None, None), ("B200:8", 64, 344064))
        self.assertEqual(run.resources(None, 32, None), (None, 32, 262144))
        self.assertEqual(run.resources("B200:8", 2, None), ("B200:8", 2, 16384))
        self.assertEqual(run.resources("H100", 64, 8192), ("H100", 64, 8192))
        # test's containers default to 8 cores and 32 GiB per GPU (4 GiB/core)
        sizes = (test.CORES_PER_GPU, test.MIB_PER_CORE)
        self.assertEqual(run.resources(None, None, None, *sizes), (None, 8, 32768))
        two = run.resources("H100:2", None, None, *sizes)
        self.assertEqual(two, ("H100:2", 16, 65536))
        self.assertEqual(run.resources("L4", 4, None, *sizes), ("L4", 4, 16384))

    def test_hourly_rate(self) -> None:
        def rate(*request: Any) -> Decimal:  # from --gpu, --cpu and --memory
            return run.hourly_rate(run.resources(*request), RATES)

        core, gib = RATES["cpu_hour_cost_sandbox"], RATES["mem_gib_hour_cost_sandbox"]
        host = 8 * core + 64 * gib  # 8 cores and 64 GiB
        self.assertEqual(rate(None, None, None), host)
        self.assertEqual(rate(None, 32, None), 32 * core + 256 * gib)
        self.assertEqual(rate(None, 8, 8192), 8 * core + 8 * gib)
        gpus = {
            "H100": "h100",
            "H100!": "h100",
            "A10": "a10g",
            "A100": "a100_40gb",
            "A100-80GB": "a100_80gb",
            "RTX-PRO-6000": "rtx6000",
            "B200+": "b200",
        }
        for gpu, name in gpus.items():
            with self.subTest(gpu=gpu):
                gpu_rate = RATES[f"gpu_hour_cost_{name}"]
                self.assertEqual(rate(gpu, None, None), host + gpu_rate)
        no_h100 = {k: v for k, v in RATES.items() if k != "gpu_hour_cost_h100"}
        with exits(self, "no GPU named h100"):
            run.hourly_rate(run.resources("H100", None, None), no_h100)
        # One of test's containers bills its cores and memory as a Function
        small = run.resources("L4", 4, 16384)
        function = 4 * RATES["cpu_hour_cost"] + 16 * RATES["mem_gib_hour_cost"]
        billed = run.hourly_rate(small, RATES, kind="")
        self.assertEqual(billed, function + RATES["gpu_hour_cost_l4"])
        # The builder bills its actual CPU and memory seconds at sandbox rates
        usage = build.Usage(180.0 * build.BUILDER_CORES, 180.0 * build.BUILDER_GIB)
        floor = build.BUILDER_CORES * core + build.BUILDER_GIB * gib
        self.assertEqual(build.cost(usage, RATES), floor / 20)

    def test_start(self) -> None:
        size = run.resources("L4", None, None)
        with mock.patch.object(run, "modal") as modal:
            run.start(lineage.Build("im-1", "commit", 0.0), size, 60)
        # Runners have an app of their own, and each says whose it is
        modal.App.lookup.assert_called_once_with("ramjet-run", create_if_missing=True)
        asked = modal.Sandbox.create.call_args.kwargs
        self.assertEqual((asked["gpu"], asked["idle_timeout"]), ("L4", 60))
        self.assertEqual(asked["tags"], {"user": getpass.getuser()})

    def test_idle_timeout(self) -> None:
        def idle(gpu: str | None) -> int:
            return run.idle_timeout(run.resources(gpu, None, None), RATES)

        self.assertEqual(idle(None), run.IDLE_MAX_SECONDS)
        self.assertEqual(idle("H100"), run.IDLE_MAX_SECONDS)
        # 8 B200s with 64 cores and 336 GiB bill $67.15 an hour: $2.50 is 134 s
        self.assertEqual(idle("B200:8"), 134)

    def test_show(self) -> None:
        h100, cpu = run.resources("H100:8", None, None), run.resources(None, None, None)
        with self.assertLogs(run.log, "INFO") as logs:
            run.show("sb-new", False, h100, Decimal("48.75"))
            run.show("sb-warm", True, cpu, Decimal("2.672"))
        self.assertEqual(
            [record.getMessage() for record in logs.records],
            [
                "sandbox sb-new (new): \033[31m$48.75/h\033[0m • H100 × 8 • 64 cores • 336 GiB",
                "sandbox sb-warm (warm): \033[31m$2.67/h\033[0m • no GPU • 8 cores • 64 GiB",
            ],
        )

    def test_runs_on(self) -> None:
        cuda13 = "7.5;8.0;8.6;9.0;10.0;12.0+PTX"
        cuda12 = "5.0;6.0;7.0;7.5;8.0;8.6;9.0"
        for name, gpu in run.GPUS.items():
            with self.subTest(gpu=name):
                blackwell = gpu.capability >= (10, 0)
                self.assertTrue(run.runs_on(gpu.capability, cuda13))
                self.assertEqual(run.runs_on(gpu.capability, cuda12), not blackwell)
        self.assertFalse(run.runs_on((10, 0), "9.0"))
        self.assertTrue(run.runs_on((10, 0), "9.0+PTX"))  # the driver compiles PTX
        self.assertTrue(run.runs_on((8, 9), "7.5 8.6"))  # CI separates with spaces
        self.assertTrue(run.runs_on((10, 0), "Hopper"))  # not judged
        with exits(self, "can't run on B200:8"):
            run.check_archs("B200:8", cuda12)
        run.check_archs(None, cuda12)
        for name, gpu in run.GPUS.items():
            with self.subTest(build_arch=name):
                self.assertTrue(run.runs_on(gpu.capability, run.build_arch(name)))
        self.assertEqual(run.build_arch("L4:2"), "8.9")
        self.assertEqual(run.build_arch("H100!"), "9.0")
        self.assertEqual(run.build_arch("B300"), "10.0")


@unittest.skipUnless(HAS_MODAL, "needs modal")
class TestBuild(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_ci_image_name(self) -> None:
        names = [
            "pytorch-linux-jammy-cuda12.6-cudnn9-py3.11-gcc11",
            "pytorch-linux-jammy-cuda13.2-cudnn9-py3-gcc11",
            "pytorch-linux-jammy-cuda13.2-cudnn9-py3-gcc11-inductor-benchmarks",
            "pytorch-linux-jammy-cuda13.2-cudnn9-py3.12-gcc11",
            "pytorch-linux-jammy-cuda13.4-cudnn9-py3.11-clang20",
        ]
        found = build.CI_IMAGE_NAME.findall(",\n".join(names) + ",")
        self.assertEqual(found, [(names[0], "12.6"), (names[1], "13.2")])

    def test_ci_python(self) -> None:
        script = (
            "  pytorch-linux-jammy-cuda13.2-cudnn9-py3-gcc11)\n"
            "    CUDA_VERSION=13.2.2\n"
            "    ANACONDA_PYTHON_VERSION=3.11\n"
            "    ;;\n"
            "  pytorch-linux-jammy-cuda13.2-cudnn9-py3.12-gcc11)\n"
            "    ANACONDA_PYTHON_VERSION=3.12\n"
            "    ;;\n"
        )
        name = "pytorch-linux-jammy-cuda13.2-cudnn9-py3-gcc11"
        self.assertEqual(build.ci_python(script, name), "3.11")
        with exits(self, "no Python"):
            build.ci_python(script, name.replace("13.2", "12.8"))

    def test_default_config(self) -> None:
        self.assertEqual(build.default_config("13.2", None), {"USE_CUDA": "0"})
        self.assertEqual(
            build.default_config("13.2", "H100"),
            {"USE_FBGEMM": "0", "TORCH_CUDA_ARCH_LIST": "9.0"},
        )
        self.assertEqual(
            build.default_config("12.6", "L4"), {"TORCH_CUDA_ARCH_LIST": "8.9"}
        )
        with mock.patch.object(build, "official_archs", return_value="8.0;9.0"):
            self.assertEqual(
                build.default_config("13.2", None, {"USE_CUDA": "1"}),
                {
                    "USE_CUDA": "1",
                    "TORCH_CUDA_ARCH_LIST": "8.0;9.0",
                    "USE_FBGEMM": "0",
                },
            )
            self.assertEqual(
                build.default_config("12.6", None, {"TORCH_CUDA_ARCH_LIST": "9.0"}),
                {"USE_CUDA": "1", "TORCH_CUDA_ARCH_LIST": "8.0;9.0"},
            )

    def test_build(self) -> None:
        builder = mock.MagicMock()
        builder.exec.return_value.stdout = []
        builder.exec.return_value.wait.return_value = 0
        builder.snapshot_filesystem.return_value.object_id = "im-1"
        # The builder bills from when Modal is asked for it until it is gone
        clock = mock.patch.object(build.time, "monotonic", side_effect=[10.0, 190.0])
        with tempfile.TemporaryDirectory() as tmp, clock:
            bundle, inputs = Path(tmp) / "build.bundle", Path(tmp) / "inputs"
            with mock.patch.object(build, "modal") as modal:
                modal.Sandbox.create.return_value = builder
                built = build.build(
                    None,
                    bundle,
                    {},
                    inputs,
                    clone=False,
                    changes={"aten/src/ATen/Foo.cpp": "M"},
                )
        expected_usage = build.Usage(180.0 * build.INCR_CORES, 180.0 * build.INCR_GIB)
        self.assertEqual(built, ("im-1", expected_usage))
        builder.terminate.assert_called_once()
        # Builders have an app of their own, and each says whose it is
        modal.App.lookup.assert_called_once_with("ramjet-build", create_if_missing=True)
        asked = modal.Sandbox.create.call_args.kwargs
        self.assertEqual(asked["tags"], {"user": getpass.getuser()})
        self.assertEqual(asked["cpu"], (build.INCR_CORES, run.MAX_CORES))
        self.assertEqual(asked["memory"], (build.INCR_GIB * 1024, run.MAX_GIB * 1024))
        # Incremental C++ edit skips submodules, pip reqs, runtimes, stage2, compileall
        commands = [
            c.args[2] for c in builder.exec.call_args_list if c.args[0] == "bash"
        ]
        self.assertFalse(any("submodule update" in c for c in commands))
        self.assertFalse(any("requirements-build.txt" in c for c in commands))
        self.assertFalse(any("install_triton_wheel" in c for c in commands))
        self.assertFalse(any("build_stage2.py" in c for c in commands))
        self.assertFalse(any("compileall" in c for c in commands))
        self.assertTrue(any("pip install -e ." in c for c in commands))
        # finally block flushes /ccache before terminate
        self.assertIn(mock.call("sync", build.CACHE_MOUNT), builder.exec.call_args_list)

    def test_build_terminates_on_second_interrupt(self) -> None:
        builder = mock.MagicMock()
        builder.filesystem.copy_from_local.side_effect = KeyboardInterrupt
        builder.exec.return_value.wait.side_effect = KeyboardInterrupt
        with tempfile.TemporaryDirectory() as tmp:
            bundle, inputs = Path(tmp) / "build.bundle", Path(tmp) / "inputs"
            with mock.patch.object(build, "modal") as modal:
                modal.Sandbox.create.return_value = builder
                with self.assertRaises(KeyboardInterrupt):
                    build.build(None, bundle, {}, inputs, clone=False)
        builder.terminate.assert_called_once()


@unittest.skipUnless(HAS_MODAL, "needs modal")
class TestCli(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_parse_args(self) -> None:
        def parse(*argv: str) -> tuple[object, ...]:
            options, command = cli.parse_args(list(argv))
            return (*vars(options).values(), command)  # in the order they're added

        cudas, stable = list(build.ci_images()), build.stable_cuda()
        pythons = build.python_versions()
        self.assertIn(stable, cudas)
        defaults = (None, None, stable, None, "info")  # every option but --gpu
        self.assertEqual(parse("run", "ls"), (None, *defaults, "run", ["ls"]))
        command = ["pytest", "test/test_nn.py", "-k", "linear or conv"]
        argv = ["--gpu", "H100", "run", *command]
        self.assertEqual(parse(*argv), ("H100", *defaults, "run", command))
        cuda, python = f"--build-cuda={cudas[-1]}", f"--python-version={pythons[-1]}"
        options = ["--cpu=16", "--memory=131072", cuda, python, "--log-level=debug"]
        argv = ["--gpu=b200+:8", *options, "run", "nvidia-smi"]  # in any case
        expected = ("B200+:8", 16, 131072, cudas[-1], pythons[-1], "debug", "run")
        self.assertEqual(parse(*argv), (*expected, argv[-1:]))
        # What follows run is the command's, its options and its --s too
        command = ["a", "--gpu", "L4", "-h", "--", "b", "--", "test"]
        self.assertEqual(parse("run", *command), (None, *defaults, "run", command))
        argv = ["run", "--", "a", "--", "b"]  # a -- right after run is not
        self.assertEqual(parse(*argv), (None, *defaults, "run", ["a", "--", "b"]))
        # test: its own options and the paths, then pytest's arguments after --
        paths = ["test/dynamo", "test/test_nn.py::TestNN"]
        listing = ("test", True, None, paths)
        argv = ["--gpu", "L4", "test", "--list", *paths]
        self.assertEqual(parse(*argv), ("L4", *defaults, *listing, []))
        argv = ["test", *paths, "--list", "--", "-k", "linear", "--", "-x"]
        pytest_args = ["-k", "linear", "--", "-x"]
        self.assertEqual(parse(*argv), (None, *defaults, *listing, pytest_args))
        running = ("test", False, None, paths)  # without --list, test runs them
        self.assertEqual(parse("test", *paths), (None, *defaults, *running, []))
        capped = ("test", False, 10, paths)
        self.assertEqual(
            parse("test", "--max-containers", "10", *paths),
            (None, *defaults, *capped, []),
        )
        bad = [
            ["run"],  # no command
            ["--gpu", "L4", "run", "--"],
            ["ls"],  # the command follows run
            ["run", "--gpu", "L4", "ls"],  # --gpu goes before run
            ["--gpu", "run", "ls"],
            ["--gpu", "Z100", "run", "ls"],
            ["--gpu", "A10:5", "run", "ls"],  # A10s go up to 4
            ["--cpu=3", "run", "ls"],
            ["--memory=1000", "run", "ls"],
            ["--build-cuda=9.9", "run", "ls"],
            ["--python-version=3.9", "run", "ls"],
            ["--log-level=dev", "run", "ls"],
            ["test", "--list"],  # no paths
            ["test"],
            ["test", "--max-containers", "0", "test/dynamo"],
            ["test", "--gpu", "L4", "--list", "test/dynamo"],  # --gpu goes before test
            ["test/dynamo"],
        ]
        for argv in bad:
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                parse(*argv)
        # Without a subcommand, the help on stderr
        for argv in [[], ["--gpu", "L4"], ["--", "ls"]]:
            said = io.StringIO()
            with self.subTest(argv=argv), contextlib.redirect_stderr(said):
                with self.assertRaises(SystemExit) as stop:
                    parse(*argv)
                self.assertEqual(stop.exception.code, 2)
                self.assertIn("subcommands:", said.getvalue())


class TestLogger(TestCase):
    hw_classification = HardwareClassification.GENERIC

    def test_lines(self) -> None:
        log, level, written = logger.log, logger.log.level, io.StringIO()
        log.addHandler(logger._HANDLER)
        self.addCleanup(log.removeHandler, logger._HANDLER)
        self.addCleanup(log.setLevel, level)
        log.setLevel("INFO")
        # A terminal shows the log: the line that asks for it rings its bell
        with mock.patch.object(logger.sys, "stderr") as stderr:
            self.assertIs(logger.terminal(), stderr)
            with logger.through(written):
                log.info("5 tests: %s", logger.bold("1 failed"), extra=logger.RING)
                log.info("4 passed", extra=logger.CONTINUED)
                log.info("/tmp/kept", extra={**logger.CONTINUED, "margin": "Logs"})
                log.info("as it is", extra=logger.VERBATIM)
            stderr.isatty.return_value = False
            self.assertIsNone(logger.terminal())
        rung, under, named, verbatim = written.getvalue().splitlines()
        start = r"^\aramjet \d\d:\d\d:\d\d  info "
        self.assertRegex(plain(rung), start + "5 tests: 1 failed$")
        self.assertIn("\033[1m1 failed\033[0m", rung)
        self.assertEqual(logger.MARGIN, len(plain(rung)) - len("\a5 tests: 1 failed"))
        self.assertEqual(under, " " * logger.MARGIN + "4 passed")
        # A row's name ends where the level does
        self.assertEqual(plain(named), " " * (logger.MARGIN - 5) + "Logs /tmp/kept")
        self.assertIn("\033[2mLogs\033[0m", named)
        self.assertEqual(verbatim, "as it is")
        # No terminal shows a log that is not set up, or that stops at warnings
        self.assertIs(logger._HANDLER.stream, sys.stderr)
        with mock.patch.object(logger.sys, "stderr"):
            log.setLevel("WARNING")
            self.assertIsNone(logger.terminal())
            log.setLevel("INFO")
            log.removeHandler(logger._HANDLER)
            self.assertIsNone(logger.terminal())


@skipIfWindows(msg="ramjet runs on Linux and macOS")
@unittest.skipUnless(HAS_MODAL, "needs modal")
class TestTest(TestCase):
    hw_classification = HardwareClassification.GENERIC
    THIS = "tools/ramjet/test_ramjet"  # this file, as run_test.py names it

    def setUp(self) -> None:
        super().setUp()
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(REPO_ROOT)
        common.repo_root.cache_clear()
        self.addCleanup(common.repo_root.cache_clear)

    def test_names(self) -> None:
        file_id = f"test/{self.THIS}.py"
        self.assertEqual(test.names([file_id]), {self.THIS: [file_id]})
        self.assertEqual(test.names(["test/tools/ramjet"]), {self.THIS: [file_id]})
        node_id = f"{file_id}::TestCli::test_parse_args"
        both = [node_id, file_id]
        self.assertEqual(test.names(both), {self.THIS: both})
        os.chdir("test/tools")  # paths are from where you are
        self.assertEqual(test.names(["ramjet/test_ramjet.py"]), {self.THIS: [file_id]})
        os.chdir(REPO_ROOT)
        everything = test.names(["test"])
        self.assertIn(self.THIS, everything)
        self.assertIn("test_torch", everything)
        # run_test.py also knows names that are not test files, such as doctests
        no_file = [n for n in everything if not Path(f"test/{n}.py").is_file()]
        self.assertEqual(no_file, [])
        bad = [
            "test/fx",  # run by test_fx.py, not on their own
            "test/fx/test_common_passes.py",
            "test/missing.py",
            "test/tools/ramjet::TestCli",  # a node id names a file
            "tools/ramjet",  # not under test/
        ]
        for path in bad:
            with self.subTest(path=path), exits(self, f"run pytest {path}"):
                test.names([path])

    def test_collect(self) -> None:
        rules = worker.allows

        def allows() -> dict[str, Any]:
            """How run_test.py runs files here, as if it ran one that is not there."""
            real = rules()
            return {**real, "runs": [*real["runs"], "tools/ramjet/missing"]}

        queues = mock.patch.object(worker.modal, "Queue")
        with tempfile.NamedTemporaryFile() as nothing, queues as queue:
            # No file changed or deleted
            here = {"ROOT": str(REPO_ROOT), "CHANGES": nothing.name, "allows": allows}
            with mock.patch.multiple(worker, DELETED=nothing.name, **here):
                started = worker.Worker()
                started.sync()
                # This file, launched as run_test.py launches it, one not there, and
                # one that run_test.py doesn't run here, which is not launched
                three = [self.THIS, "tools/ramjet/missing", "tools/ramjet/unrun"]
                args = ["-k", "test_names", "-v"]
                collected, missing, unrun = started.collect(three, args, "qu-1")
                done = told(queue)
                # More than it lists at once: by forks of one process, and the file
                # that fails there by a process of its own after all
                with mock.patch.object(worker, "AT_ONCE", 1):
                    forked, failed, _ = started.collect(three, args, "qu-1")
                # One that can't say how far it is collects all the same
                queue.from_id.return_value.put.side_effect = ConnectionError("no queue")
                with mock.patch.object(worker, "COLLECT_SECONDS", 0.01):
                    (slow,) = started.collect([self.THIS], [], "qu-1")
        queue.from_id.assert_called_with("qu-1")
        ids = [f"test/{self.THIS}.py::TestTest::test_names"]
        self.assertEqual((collected["ids"], collected["error"]), (ids, ""))
        # On the queue: each file, as it is done
        self.assertEqual(done, [three[2], *three[:2]])
        self.assertEqual((unrun["ids"], unrun["error"], unrun["seconds"]), ([], "", 0))
        runs = [file["runs"] for file in (collected, missing, unrun)]
        self.assertEqual(runs, [True, True, False])
        self.assertEqual(forked, {**collected, "seconds": forked["seconds"]})
        self.assertEqual(failed, {**missing, "seconds": failed["seconds"]})
        self.assertGreater(collected["seconds"], 0)
        self.assertEqual((collected["serial"], collected["alone"]), ([], False))
        self.assertEqual(missing["ids"], [])
        self.assertIn("missing.py", missing["error"])
        gave_up = ([], "still collecting after 0.01 s")
        self.assertEqual((slow["ids"], slow["error"]), gave_up)

    def test_fork(self) -> None:
        # Stand-ins for test files in a container's /pytorch: most lead with
        # common_utils, which collect.py then imports before it forks them
        leading = "import torch.testing._internal.common_utils\n"
        files = {
            "test_env": ENV,
            "test_how": HOW,
            "test_quiet": leading,
            "test_same": leading,
            "test_signal": "import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n",
            "test_slow": f"{HOW}import time\ntime.sleep(600)\n",
        }
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        (root / "test").mkdir()
        (root / "nothing").touch()  # changed or deleted
        (root / "dies.py").write_text("raise SystemExit(1)\n")
        for name, text in files.items():
            (root / f"test/{name}.py").write_text(text)
        here = {"ROOT": str(root), "CHANGES": str(root / "nothing")}
        allows = {"alone": ["test_quiet"], "runs": list(files)}
        for patcher in [
            mock.patch.multiple(worker, DELETED=str(root / "nothing"), **here),
            mock.patch.object(worker, "allows", return_value=allows),
            mock.patch.object(worker, "AT_ONCE", 2),
        ]:
            patcher.start()
            self.addCleanup(patcher.stop)
        queue = mock.patch.object(worker.modal, "Queue").start()
        self.addCleanup(mock.patch.stopall)
        started = worker.Worker()
        started.sync()
        two = ["test_env", "test_how"]  # each by a process of its own
        usual = started.collect(two, [], "qu-1")
        told(queue)
        env, how, quiet, _, killed = started.collect(list(files)[:5], [], "qu-1")
        done = told(queue)
        # Done first: the files whose forks end, as they do, then the one that
        # fails in its fork, which a signal ends: it says nothing
        self.assertEqual(sorted(done[:4]), list(files)[:4])
        self.assertEqual(done[4], "test_signal")
        self.assertEqual(killed["error"], "python exited with -9")
        # A file is forked once collect.py has imported what the file leads with,
        # and no more: one that sets the environment first finds it read as it set it
        self.assertEqual(env["ids"], ["test/test_env.py::slow tests True"])
        said = "__main__ test_how.py --use-pytest test_how.py . True True"
        self.assertEqual(how["ids"], [f"test/test_how.py::{said}"])
        both = [{**file, "seconds": 0} for file in (env, how)]
        self.assertEqual(both, [{**file, "seconds": 0} for file in usual])
        # A file that starts no pytest has no tests
        nothing = {"name": "test_quiet", "ids": [], "alone": True}
        self.assertEqual(quiet, {**how, **nothing, "seconds": quiet["seconds"]})
        # A second for each file: enough in a fork that has common_utils already.
        # The file that takes longer is ended, and then fails on its own too
        three = ["test_how", "test_slow", "test_quiet"]
        with mock.patch.object(worker, "COLLECT_SECONDS", 1):
            again, slow, _ = started.collect(three, [], "qu-1")
            done = told(queue)
            # If collect.py dies, each file is listed by a process of its own
            with mock.patch.object(worker, "FORKS", str(root / "dies.py")):
                alone = started.collect(three, [], "qu-1")
        self.assertEqual(done, [three[0], three[2], three[1]])
        self.assertEqual(again["ids"], how["ids"])
        self.assertEqual(slow["error"], "still collecting after 1 s")
        self.assertEqual([found["name"] for found in alone], three)
        self.assertEqual(alone[1]["error"], slow["error"])

    def test_leads(self) -> None:
        # What a file imports of torch before it does anything else, with the
        # packages: what it imports after a statement, or after a module beside it,
        # is not what it leads with
        texts = {
            "a.py": '"""Its docstring."""\nimport os, torch.nn as nn\nfrom torch import fx\n',
            "b.py": "# -*- coding: utf-8 -*-\nfrom torch.fx import (\n    Graph,\n)\nX = 1\nimport torch.nn\n",
            "c.py": "import numpy\nimport typing\nfrom a import nn\nimport torch\n",
            "d.py": "import os\nif os.name:\n    import torch\n",
            "e.py": "from . import a\nimport torch\n",
            "f.py": "not python\n",
        }
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "typing").mkdir()  # as test/typing, which is no package
            for name, text in texts.items():
                Path(tmp, name).write_text(text)
            paths = [f"{tmp}/{name}" for name in [*texts, "none.py"]]
            led = [sorted(collect.leads(path)) for path in paths]
            torch_nn, torch_fx = ["torch", "torch.nn"], ["torch", "torch.fx"]
            self.assertEqual(led, [torch_nn, torch_fx, [], [], [], [], []])
            # A module that needs CUDA to import is left to each file, as is one that
            # fails to import
            Path(tmp, "needs_cuda.py").write_text("import torch\ntorch.cuda.init()\n")
            with mock.patch.object(sys, "path", [tmp, *sys.path]):
                for name in ("needs_cuda", "no_such_module", "json"):
                    collect.bring(name)
        self.assertNotIn("needs_cuda", sys.modules)
        self.assertNotIn(collect.NVML_CHECK, os.environ)

    def test_serial(self) -> None:
        # pytest's plugin, as a container loads it to collect a file: it writes the
        # tests marked @serialTest, also those that the other arguments leave out
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "test_marked.py").write_text(MARKED)
            plugin = ["-p", worker.SERIAL, f"--ramjet-serial={tmp}/marked"]
            pytest = [sys.executable, "-m", "pytest", "--collect-only", "-q", tmp]
            output = {"capture_output": True, "text": True}
            collect = [*pytest, *plugin, "-k", "plain"]
            done = subprocess.run(collect, cwd=REPO_ROOT, **output)
            marked = Path(tmp, "marked").read_text()
        self.assertEqual(done.returncode, 0, done.stderr + done.stdout)
        self.assertIn("test_marked.py::test_plain", done.stdout)
        self.assertNotIn("test_alone", done.stdout)
        both = ["test_marked.py::test_alone", "test_marked.py::TestClass::test_alone"]
        self.assertEqual(marked.split("\n"), both)

    def test_timed(self) -> None:
        kept = {
            "test_a": ["test/test_a.py::A::test_here", "test/test_a.py::A::test_other"],
            "test_b": [f"test/test_b.py::B::test_{n}" for n in range(4)],
            "test_new": ["test/test_new.py::New::test_new"],
        }
        ci = {
            "test/test_a.py::A::test_here": (4.0, 1.0),
            "test/test_a.py::A::test_other": (None, 2.0),
            "test/test_b.py::B::test_0": (1.0, 5.0),
            "test/test_b.py::B::test_2": (3.0, 5.0),
        }
        with (
            mock.patch.object(times, "fetch", return_value=ci) as fetch,
            self.assertLogs(test.log, "DEBUG") as logs,
        ):
            timed = test.timed(kept, run.resources("L4", None, None))
        fetch.assert_called_once_with(
            {"test/test_a.py": 2, "test/test_b.py": 4, "test/test_new.py": 1},
            "NVIDIA L4",
            1,
        )
        # CI's seconds: here, else anywhere, else its file's median, else a guess
        expected = {
            "test_a": [4.0, 2.0],
            "test_b": [1.0, 2.0, 3.0, 2.0],
            "test_new": [test.GUESS_SECONDS],
        }
        seconds = {name: [s / test.SLOWDOWN for _, s in timed[name]] for name in timed}
        self.assertEqual(seconds, expected)
        ids = {name: [nodeid for nodeid, _ in tests] for name, tests in timed.items()}
        self.assertEqual(ids, kept)
        sources = "3 tests with 1 x NVIDIA L4, 1 on other machines, 3 guessed"
        logged = [f"{r.levelname} {r.getMessage()}" for r in logs.records]
        self.assertEqual(logged, [f"DEBUG CI's times: {sources}"])

    def test_at_once(self) -> None:
        cores = "running 6 test processes at once: 8 cores fit no more"
        memory = "running 3 test processes at once: 16 GiB fit no more"
        one = "running 1 test process at once: 1 core fits no more"
        # --gpu, --cpu and --memory, the test processes a container runs at once,
        # and what ramjet says when its GPU has room for more than its cores and
        # memory fit
        cases = [
            ((None, None, None), 6, []),
            ((None, 64, None), 48, []),
            ((None, 2, None), 1, []),
            ((None, 1, None), 1, []),  # one at least
            ((None, 16, 16384), 3, []),  # 16 GiB / 5 GiB fits 3 procs
            (("L4", None, None), 5, []),  # 23 // 4 = 5 fit in L4 VRAM
            (("T4", None, None), 3, []),
            (("L4", 16, None), 5, []),  # GPU VRAM fits no more
            (("L4:2", None, None), 5, []),
            (("H100", None, None), 6, [cores, "H100 fits 20 with --cpu 32"]),
            (
                ("H100", 16, 16384),
                3,
                [memory, "H100 fits 20 with --cpu 32 --memory 131072"],
            ),
            (
                ("B200", 32, None),
                24,
                [
                    "running 24 test processes at once: 32 cores fit no more",
                    "B200 fits 48 with --cpu 64",
                ],
            ),
            (("A10", 1, None), 1, [one, "A10 fits 5 with --cpu 8"]),
        ]
        sizes = (test.CORES_PER_GPU, test.MIB_PER_CORE)
        for asked, procs, says in cases:
            with self.subTest(asked=asked), self.assertLogs(test.log, "DEBUG") as logs:
                resources = run.resources(*asked, *sizes)
                self.assertEqual(test.at_once(resources), procs)
            said = [r for r in logs.records if r.levelname == "INFO"]
            self.assertEqual([r.getMessage() for r in said], says)
            # What to ask for goes on under the line
            under = [getattr(r, "continued", False) for r in said]
            self.assertEqual(under, [False, True][: len(said)])
        fit = "test processes that fit: 0 in 1 core, 0 in 4 GiB, 5 in a GPU's 23 GiB"
        self.assertEqual(logs.records[-1].getMessage(), fit)

    def test_meter(self) -> None:
        spans = {0.2: "1 s", 40: "40 s", 59.6: "1 min", 359: "6 min", 3600: "1 h"}
        spans[4350] = "1 h 12 min"
        self.assertEqual({s: progress.span(s) for s in spans}, spans)
        self.assertEqual(progress.clock(149.9), "2:29")
        meter = progress.Meter("L4", Decimal("3.60"), began=0.0, asked=0.0)
        asked = [10.0, 70.0, 100.0]
        with mock.patch.object(progress.time, "monotonic", side_effect=asked):
            meter.told(2, "collecting")  # after 10 s without a container
            meter.told(1, "collecting")  # after a minute with two
            meter.told(0, "running")  # after 30 s with one
        self.assertEqual((meter.containers, meter.billed), (0, 150.0))
        spent = {"waiting": 10.0, "collecting": 60.0, "running": 30.0}
        self.assertEqual(meter.spent, spent)
        self.assertEqual(meter.cost(100.0), "$0.15")
        meter.containers = 2  # which bill since Modal last said
        self.assertEqual(meter.cost(150.0), "$0.25")
        meter.built = Decimal("0.65")  # the run's build, which its price starts at
        self.assertEqual(meter.cost(150.0), "$0.90")
        self.assertEqual([meter.named(n) for n in range(3)], ["no L4", "1 L4", "2 L4"])
        cpu = progress.Meter(None, Decimal("0.25"))
        named = ["no container", "1 container", "2 containers"]
        self.assertEqual([cpu.named(n) for n in range(3)], named)
        # Of those the run can use now, which the two there are may be more than
        of = [plain(progress.paint(meter.of(n))) for n in (0, 1, 7)]
        self.assertEqual(of, ["2 L4", "1/1 L4", "2/7 L4"])
        of = [plain(progress.paint(cpu.of(n))) for n in (0, 1, 1500)]
        self.assertEqual(of, ["no container", "0/1 container", "0/1,500 containers"])
        self.assertEqual(progress.paint(meter.of(7)), "2/7\033[2m L4\033[0m")
        where = "10 s with no L4 • 1 min collecting • 30 s running"
        self.assertEqual(meter.where(), where)

    def test_collecting(self) -> None:
        def rows(state: Any, now: float, width: int = 60) -> list[str]:
            return [plain(progress.paint(row)) for row in state.rows(now, width)]

        meter = progress.Meter("L4", Decimal("1.12"), began=0.0, asked=0.0)
        state = progress.Collecting(meter, 152)
        waited = "no L4 yet • %s • nothing billed"
        self.assertEqual(rows(state, 120.0), [waited % "2:00"])
        # After TIP_SECONDS: the other GPUs CI tests on, if it tests on this one
        free = "Ctrl-C is free while nothing runs"
        tip = [waited % "9:22", f"try --gpu A10 or T4: {free}"]
        self.assertEqual(rows(state, 562.0), tip)
        other = progress.Meter("H100", Decimal("4.50"), began=0.0, asked=0.0)
        self.assertEqual(rows(progress.Collecting(other, 152), 562.0)[1], free)
        self.assertEqual(progress.line(state, 562.0), waited % "9:22")
        # A run that built has billed its build by then
        built = progress.Meter("L4", Decimal("1.12"), Decimal("0.65"), 0.0, 0.0)
        after = progress.Collecting(built, 152)
        self.assertEqual(rows(after, 120.0), ["no L4 yet • 2:00 • $0.65"])
        self.assertEqual(state.title(), "ramjet: no L4 yet")
        self.assertFalse(state.working())
        self.assertEqual(state.news(), (0, 0))
        # The container has 52 files back, and how long collecting has taken goes on
        # from the wait for it
        meter.containers, meter.asked, meter.billed = 1, 900.0, 120.0
        state.back.update(map(str, range(52)))
        facts = "collecting 34% • 52/152 files • 1/1 L4 • 15:01 • $0.04"
        self.assertEqual(rows(state, 901.0), [facts])
        self.assertEqual(progress.line(state, 901.0), facts)
        # In a row too narrow for them, facts give way: how far the files are, then
        # the cost, how long it has taken and the containers
        rest = facts[:11] + facts[17:]
        narrow = {53: rest, 47: rest[:-8], 39: rest[:-16], 31: rest[:23]}
        self.assertEqual({w: rows(state, 901.0, w)[0] for w in narrow}, narrow)
        self.assertEqual(rows(state, 901.0, 5), ["collecting 52/152 files"])
        self.assertEqual(state.title(), "ramjet: collecting")
        self.assertTrue(state.working())
        self.assertEqual(state.news(), (1, 3))
        # On a terminal: after the start of a line of the log, with a mark that
        # turns, and to a space short of the terminal's end at most
        (first,) = progress.drawn(state, 901.0, 13, progress.ROWS, 120)
        start = r"^ramjet \d\d:\d\d:\d\d     ⠸ "
        self.assertRegex(plain(first), start + re.escape(facts) + "$")
        self.assertIn("collecting \033[1m34%\033[0m", first)
        self.assertIn("52\033[2m/152 files\033[0m", first)
        self.assertTrue(first.endswith("\033[35m$0.04\033[0m"))
        (first,) = progress.drawn(state, 901.0, 13, progress.ROWS, 70)
        self.assertTrue(plain(first).endswith(f" ⠸ {rest[:-8]}"))
        meter.containers = 0  # the mark turns only while containers work
        (first,) = progress.drawn(state, 901.0, 13, 8, 80)
        self.assertRegex(plain(first), r"   · collecting 34% • 52/152 files")
        self.assertIn(" • 0/1 L4 • 15:01 • $0.04", rows(state, 901.0)[0])
        # Of three calls that aren't back, two have a container
        state.calls, meter.containers = 3, 2
        self.assertIn(" • 2/3 L4 • 15:01 • $0.04", rows(state, 901.0)[0])

    def test_running(self) -> None:
        def rows(now: float, width: int = 66) -> list[str]:
            return [plain(progress.paint(row)) for row in state.rows(now, width)]

        def wide(now: float, most: int = progress.ROWS, width: int = 60) -> list[str]:
            return [plain(progress.paint(r)) for r in state.wide(now, most, width)]

        def shard(*files: tuple[str, int]) -> test.Shard:
            """A shard of 100 s whose test files each run so many tests."""
            tests = {
                name: [f"{name}::{n}" for n in range(size)] for name, size in files
            }
            return test.Shard(100.0, tests)

        wrapped = "dynamo/test_nested_graph_breaks_wrapped_once_more"
        a, c = "dynamo/test_a", "nn/test_c"
        b1, b2 = "test_b1", "test_b2"
        d, e = "dynamo/test_d", "test_e"
        shards = [
            shard((a, 10)),
            shard((b1, 12), (b2, 7), (c, 1)),
            shard((d, 30)),
            shard((wrapped, 38), (e, 2)),
        ]
        meter = progress.Meter("L4", Decimal("3.60"), began=0.0, asked=180.0)
        meter.containers, meter.billed = 2, 100.0
        state = progress.Running(meter, shards, began=60.0)
        self.assertEqual(state.sizes, [10, 20, 30, 40])
        self.assertEqual(state.shares[1], {b1: 12, b2: 7, c: 1})
        state.back.append({"shard": 1, "seconds": 160.0})
        # A container is on a shard since it first said so, in the slot it names:
        # ta-1 takes the third shard beside its first, in its second slot. Then it
        # says how far the shard's test files are: how many tests of each have
        # ended, and which run. One runs since it was first heard of
        case = ("test/test_b2.py", "TestB", "test_case")
        on_d = {d: ("test/dynamo/test_d.py", "TestD", "test_case")}
        # test_b1 has ended its tests. An extra file is not of the shard
        done, extra = {b1: 12, b2: 3}, "test_extra"
        running = {b1: None, b2: case, c: None, extra: None}
        times = [0.0, 100.0, 150.0, 160.0, 170.0, 175.0]
        with mock.patch.object(progress.time, "monotonic", side_effect=times):
            state.report(1, "ta-1", 1, {}, {})
            state.report(2, "ta-2", 1, {}, {})
            state.report(3, "ta-1", 2, {}, {})
            state.report(2, "ta-2", 1, {}, {b1: None, b2: None})
            state.report(2, "ta-2", 1, done, running)
            state.report(3, "ta-1", 2, {d: 5}, on_d)
        # The shards that aren't back, the longest on its shard first
        on = progress.Flight
        heard = {b1: 160.0, b2: 160.0, c: 170.0, extra: 170.0}
        on_b = on(2, "ta-2", 100.0, 1, done, running, heard)
        beside = on(3, "ta-1", 150.0, 2, {d: 5}, on_d, {d: 175.0})
        self.assertEqual(state.flying(), [on_b, beside])
        state.failed = 2
        # The tests that have ended: a shard's 10, and 20 of the shards that run.
        # The two containers are of the three that the shards not back could each
        # have. The shards went out two minutes ago
        facts = "testing 30% • 30/100 tests • 2 FAILED • 2/3 L4 • 2:00 • $0.10"
        self.assertEqual(rows(180.0), [facts])
        # The price is the run's, not the tests': it starts at what collecting cost
        collected = progress.Collecting(meter, 152, back={"test_a"})
        self.assertEqual(state.facts(180.0)["cost"], collected.facts(180.0)["cost"])
        (painted,) = state.rows(180.0, 66)
        styled = "\033[1m30%\033[0m", "30\033[2m/100 tests\033[0m"
        styled += "\033[31m2 FAILED\033[0m", "\033[35m$0.10\033[0m"
        self.assertEqual([s for s in styled if s in progress.paint(painted)], [*styled])
        self.assertEqual(state.title(), "ramjet 30% • 2 failed")
        self.assertEqual(state.news(), (2, 3))
        # In a row too narrow for them, facts give way: how far the tests are, then
        # the cost, how long they have run and the containers. A line of the log,
        # which starts two columns in, is too narrow for the first
        rest = facts[:8] + facts[14:]
        self.assertEqual(progress.line(state, 180.0), rest)
        narrow = {60: rest, 54: rest[:-8], 46: rest[:-15], 39: rest[:31]}
        self.assertEqual({w: rows(180.0, w)[0] for w in narrow}, narrow)
        self.assertEqual(rows(180.0, 5), ["testing 30/100 tests • 2 FAILED"])
        self.assertIn("2/3 L4 • 4:00 • ", rows(300.0)[0])
        # A row for each test process that runs and has tests left, the longest on
        # its file first: where it runs, how long it has been on its file, how many
        # of its tests have ended, and the test it runs, or before its first, its
        # file. Where it runs is its runner's name, then its container's number, in
        # the order the containers came (ta-2 is the second), and its shard's slot
        processes = [
            " L4 (2.1)  0:20 [ 3/ 7] test_b2.py::TestB::test_case",
            " L4 (2.1)  0:10 [ 0/ 1] test_c.py",
            " L4 (1.2)  0:05 [ 5/30] test_d.py::TestD::test_case",
        ]
        self.assertEqual(wide(180.0), processes)
        # Where it runs is dim, as the count of tests is
        dimmed = "\033[2m L4 (2.1) \033[0m 0:20 \033[2m[ 3/ 7] \033[0mtest_b2.py"
        self.assertIn(dimmed, progress.paint(state.wide(180.0, progress.ROWS, 60)[0]))
        # As wide as the terminal at most, less a space: a name is cut at its end
        self.assertEqual(wide(180.0, width=30)[0], " L4 (2.1)  0:20 [ 3/ 7] test…")
        drawn = progress.drawn(state, 180.0, 0, progress.ROWS, 89)
        self.assertEqual([plain(row) for row in drawn[1:]], processes)
        self.assertTrue(plain(drawn[0]).endswith(f" ⠋ {facts}"))
        # No more rows than fit: the other processes are counted, from the column
        # the containers start in
        more = " … and 2 more running"
        short = [" L4 (2.1)  0:20 [3/7] test_b2.py::TestB::test_case", more]
        self.assertEqual(wide(180.0, most=1), short)
        self.assertEqual(wide(180.0, most=0), [])
        # Modal moves a shard to another container: the first one's rows go, and
        # the next shard there has the slot it left. A process has ended no more
        # tests than it has
        long = (f"test/{wrapped}.py", "TestW", "test_case")
        with mock.patch.object(progress.time, "monotonic", return_value=190.0):
            state.report(2, "ta-3", 1, {}, {})
            state.report(4, "ta-2", 1, {wrapped: 9, e: 99}, {wrapped: long, e: None})
        moved = [
            " L4 (1.2)  0:25 [ 5/30] test_d.py::TestD::test_case",
            " L4 (2.1)  0:10 [ 9/38] test_nested_graph_breaks_wrapped_o…",
        ]
        self.assertEqual(wide(200.0), moved)
        self.assertEqual(state.tests(), (26, 100))
        # A file that has ended has no row, whatever tests it has left
        with mock.patch.object(progress.time, "monotonic", return_value=210.0):
            state.report(3, "ta-1", 2, {d: 20}, {})
            self.assertEqual(wide(220.0), [moved[1].replace("0:10", "0:30")])
            state.report(3, "ta-1", 2, {d: 21}, {d: on_d[d]})
        last = "0:10 [21/30] test_d.py::TestD::test_case"
        self.assertEqual(wide(220.0)[1], f" L4 (1.2)  {last}")
        # The shard moves on until the tenth container has it: in every row, where
        # the process runs is then as wide as in that one. Without a GPU, a runner
        # is a CPU
        with mock.patch.object(progress.time, "monotonic", return_value=210.0):
            for n in range(4, 11):
                state.report(3, f"ta-{n}", 1, {d: 21}, {d: on_d[d]})
        tenth = [
            " L4 (2.1)   0:30 [ 9/38] test_nested_graph_breaks_wrapped_…",
            f" L4 (10.1)  {last}",
        ]
        self.assertEqual(wide(220.0), tenth)
        with mock.patch.object(meter, "gpu", None):
            self.assertEqual(wide(220.0)[1], f" CPU (10.1)  {last}")
        # A container more than the shards not back isn't counted. With every shard
        # back, the run can use none: those there are
        state.back.append({"shard": 4, "seconds": 20.0})
        meter.containers = 3
        self.assertIn(" • 2/2 L4 • 15:40 • $", rows(1000.0)[0])
        state.back.extend({"shard": shard, "seconds": 20.0} for shard in (2, 3))
        self.assertIn(" • 3 L4 • 15:40 • $", rows(1000.0)[0])
        self.assertEqual(progress.Running(meter, shards).working(), False)

    def test_block(self) -> None:
        terminal = io.StringIO()
        with progress.Block(terminal) as block:
            self.assertEqual(terminal.getvalue(), "\033[?25l\033[22;2t")  # no cursor
            block.draw(["one", "two"], "ramjet 1%")
            drawn = terminal.getvalue()
            self.assertEqual(shows(drawn), ["one", "two", ""])
            self.assertIn("\033]2;ramjet 1%\a\033[?7l", drawn)  # named; rows are cut
            block.draw(["one", "two"], "ramjet 1%")
            self.assertEqual(terminal.getvalue(), drawn)  # the same: nothing to draw
            block.write("a long line of the log\nand its second\n")
            block.draw(["three"], "ramjet 1%")
            rows = ["a long line of the log", "and its second", "three", ""]
            self.assertEqual(shows(terminal.getvalue()), rows)
            self.assertEqual(terminal.getvalue().count("\033]2;"), 1)
            size = (progress.ROWS, progress.COLUMNS)  # as in 24 rows of 80
            self.assertEqual(block.room(), size)
        self.assertEqual(shows(terminal.getvalue()), rows[:2] + [""])
        self.assertTrue(terminal.getvalue().endswith("\033[23;2t\033[?25h"))

    def test_shown(self) -> None:
        meter = progress.Meter("L4", Decimal("1.12"))
        state = progress.Collecting(meter, 10)
        asked: list[int] = []

        def ask() -> None:
            asked.append(len(asked))
            if len(asked) == 2:  # as when Modal can't be asked
                raise ConnectionError("no answer")
            meter.containers = min(len(asked), 3)

        # No terminal: a line when there is news, and never two within APART_SECONDS
        often = mock.patch.multiple(progress, POLL_SECONDS=0.01, APART_SECONDS=0)
        with often, self.assertLogs(progress.log, "DEBUG") as logs:
            with progress.shown(state, ask):
                deadline = time.monotonic() + 60
                while len(logs.records) < 3:  # the third poll's containers are news
                    self.assertLess(time.monotonic(), deadline, "no third line")
                    time.sleep(0.01)
                time.sleep(0.05)  # no line without news
            first, second, third = (record.getMessage() for record in logs.records)
            self.assertEqual(second, "no word from Modal: ConnectionError('no answer')")
            line = r"^  collecting 0% • 0/10 files • 1/1 L4 • 0:\d\d • \$0\.0\d$"
            self.assertRegex(first, line)
            self.assertRegex(third, line)
            polls = len(asked)
            time.sleep(0.05)
            self.assertEqual(len(asked), polls)  # it stopped with the block
        # ... but one after QUIET_SECONDS without any
        quiet = {"POLL_SECONDS": 0.01, "APART_SECONDS": 0, "QUIET_SECONDS": 0.03}
        heard = self.assertLogs(progress.log, "INFO")
        with mock.patch.multiple(progress, **quiet):
            with heard as logs, progress.shown(state, ask):
                deadline = time.monotonic() + 60
                while len(logs.records) < 2:
                    self.assertLess(time.monotonic(), deadline, "no second line")
                    time.sleep(0.01)
        for record in logs.records[:2]:  # the same, but for how long it has taken
            self.assertRegex(record.getMessage(), line)
        # Modal is asked once more as the block ends
        del asked[:]
        with progress.shown(state, ask):
            pass
        self.assertEqual(asked, [0])
        # On a terminal: the block under the log's lines, gone when it ends
        terminal = io.StringIO()
        logger.log.addHandler(logger._HANDLER)
        self.addCleanup(logger.log.removeHandler, logger._HANDLER)
        fast = mock.patch.object(progress, "FRAME_SECONDS", 0.01)
        with fast, mock.patch.object(progress, "terminal", return_value=terminal):
            with progress.shown(state, ask):
                deadline = time.monotonic() + 60
                while "0/10 files" not in plain(terminal.getvalue()):
                    self.assertLess(time.monotonic(), deadline, "no block")
                    time.sleep(0.01)
                logger.log.error("a line")
                line, facts, _ = shows(plain(terminal.getvalue()))
        self.assertRegex(line, r"^ramjet \d\d:\d\d:\d\d error a line$")
        start = r"^ramjet \d\d:\d\d:\d\d     . "
        row = r"collecting 0% • 0/10 files • 1/1 L4 • \d:\d\d • \$0\.0\d$"
        self.assertRegex(facts, start + row)
        self.assertEqual(shows(plain(terminal.getvalue())), [line, ""])
        self.assertIs(logger._HANDLER.stream, sys.stderr)

    def test_calls(self) -> None:
        workers = mock.MagicMock()  # stands in for the class on Modal
        lost = ConnectionError("container lost")
        names = ["test_a", "test_b", "test_c", "test_d", "test_e"]
        files = [{"name": name, "ids": [f"{name}::test"]} for name in names]
        collector = workers.return_value.collect
        collector.get_current_stats.return_value.num_total_runners = 0
        queues = mock.patch.object(test.modal, "Queue").start()
        self.addCleanup(mock.patch.stopall)
        queue = queues.ephemeral.return_value.__enter__.return_value
        queue.get_many.return_value = []

        def collect(calls: Any, **options: Any) -> Any:
            # Two files a call at most: three calls at once, each with files that
            # follow each other, and with the queue to say on how far it is
            shares = [names[:1], names[1:3], names[3:]]
            given = [(share, ["-v"], queue.object_id) for share in shares]
            unordered = {"order_outputs": False, "return_exceptions": True}
            self.assertEqual((calls, options), (given, unordered))
            wait_for(self, logs, r"  no L4 yet • 0:\d\d • nothing billed")
            collector.get_current_stats.return_value.num_total_runners = 2
            took = r" L4 • 0:\d\d • \$0\.00"
            wait_for(self, logs, r"  collecting 0% • 0/5 files • 2/3" + took)
            # Each file as it is done, which is in no order: read again at the next
            # poll, as when Modal starts a call anew and its container says it again
            queue.get_many.return_value = ["test_e", "test_b"]
            wait_for(self, logs, r"  collecting 40% • 2/5 files • 2/3" + took)
            yield files[3:]  # the calls come back in no order either
            wait_for(self, logs, r"  collecting 60% • 3/5 files • 2/2" + took)
            yield lost
            yield files[:1]

        collector.starmap = collect
        meter = progress.Meter("L4", Decimal("1.12"))
        # A line at every poll, as if each had news
        often = {"POLL_SECONDS": 0.01, "APART_SECONDS": 0, "QUIET_SECONDS": 0}
        often = mock.patch.multiple(progress, **often)
        few = mock.patch.object(test, "CALL_FILES", 2)
        with few, often, self.assertLogs(test.log, "INFO") as logs:
            found = test.collect(workers, names, ["-v"], meter)
        # In the order of names, without the files of the call that Modal lost
        self.assertEqual(found, [files[0], *files[3:]])
        failed = f"collecting failed:\n{lost!r}"
        self.assertIn(failed, [record.getMessage() for record in logs.records])
        queue.get_many.assert_called_with(test.QUEUE_ITEMS, block=False)
        queue.get_many.return_value = []
        # If Modal takes no call, no file's tests are back
        collector.starmap = mock.Mock(side_effect=lost)
        with self.assertLogs(test.log, "ERROR") as logs:
            self.assertEqual(test.collect(workers, names, ["-v"], meter), [])
        self.assertEqual(logs.records[0].getMessage(), failed)
        # Shards: one call each, to the same containers, first done first. Each
        # container says on a queue how far its shard's test files are
        long, short = {"test_a": ["a1", "a2"]}, {"test_b": ["b1"]}
        shards = [test.Shard(9.0, long), test.Shard(5.0, short)]
        state = progress.Running(meter, shards)
        runner = workers.return_value.run
        stats = runner.get_current_stats.return_value
        stats.num_total_runners = 0

        def ran(calls: Any, **options: Any) -> Any:
            asked = {"kwargs": told_all, "return_exceptions": True}
            started = queue.object_id
            self.assertEqual(calls, [(1, long, started), (2, short, started)])
            self.assertEqual(options, {**asked, "order_outputs": False})
            took = r" L4 • 0:\d\d • \$0\.00"
            wait_for(self, logs, r"  testing 0% • 0/3 tests • 0/2" + took)
            stats.num_total_runners = 1
            queue.get_many.return_value = [(2, "ta-1", 1, {}, {})]
            wait_for(self, logs, r"  testing 0% • 0/3 tests • 1/2" + took)
            self.assertEqual(state.flying()[0].shard, 2)
            yield {"shard": 2, "seconds": 4.0}
            # The tests that have ended: the shard's, and one of the next shard
            a2 = ("test/test_a.py", "A", "a2")
            word = (1, "ta-1", 1, {"test_a": 1}, {"test_a": a2})
            queue.get_many.return_value = [word]
            wait_for(self, logs, r"  testing 66% • 2/3 tests • 1/1" + took)
            yield lost

        runner.starmap = ran
        told_all = {"args": ["-v"], "threads": 4}
        fleet = test.Fleet(workers, workers, "")
        with often, self.assertLogs(test.log, "INFO") as logs:
            results = list(test.run(fleet, told_all, state))
        self.assertEqual(results, [{"shard": 2, "seconds": 4.0}, lost])
        queue.get_many.assert_called_with(test.QUEUE_ITEMS, block=False)
        self.assertEqual(meter.spent.keys(), {"waiting", "collecting", "running"})

    def test_outcomes(self) -> None:
        a = "test/test_a.py::A::"
        boom = "AssertionError: boom\n\nmore"
        first = [
            json.dumps({"type": "report", "schema_version": "1.0"}),
            run_line(f"{a}test_pass", "passed"),
            run_line(f"{a}test_fail", "failed", "AssertionError: first", at=10),
            run_line(f"{a}test_flaky", "passed", at=21),  # after it failed, below
            run_line(f"{a}test_flaky", "error", "RuntimeError: once", at=20),
            run_line(f"{a}test_skip", "skipped", "no CUDA"),
            run_line(f"{a}test_other", "failed", "not sent"),
            run_line("test/test_a.py::test_function", "xfailed", "known"),
            run_line("test/test_a.py::Outer::Inner::test_nested", "passed"),
            run_line(f"{a}test_param[a::b]", "passed"),
        ]
        # A later process ran the failure again, and died on the test after it
        second = [
            run_line(f"{a}test_fail", "failed", boom, at=50),
            run_line(f"{a}test_crash", "crashed", "exit code -6 (SIGIOT)", at=60),
            run_line(f"{a}test_missing", "passed")[:40],
        ]
        reports = {"1.jsonl": "\n".join(first), "2.jsonl": "\n".join(second)}
        sent = {
            f"{a}test_pass": ("passed", ""),
            f"{a}test_fail": ("failed", boom),
            f"{a}test_flaky": ("flaky", "RuntimeError: once"),
            f"{a}test_skip": ("skipped", "no CUDA"),
            "test/test_a.py::test_function": ("xfailed", "known"),
            "test/test_a.py::Outer::Inner::test_nested": ("passed", ""),
            f"{a}test_param[a::b]": ("passed", ""),
            f"{a}test_crash": ("crashed", "exit code -6 (SIGIOT)"),
            f"{a}test_missing": ("not_run", ""),  # the line of its run is torn
        }
        self.assertEqual(test.outcomes(reports, list(sent)), sent)

    def test_execute(self) -> None:
        a, flaky = "test/test_a.py::A::", "test/test_b.py::B::test_flaky"
        ok, bad, gone = f"{a}test_pass", f"{a}test_fail", f"{a}test_gone"
        lost = "test/test_c.py::C::test_lost"
        shards = [
            test.Shard(120.0, {"test_a": [ok, bad, gone]}),
            test.Shard(60.0, {"test_b": [flaky]}),
            test.Shard(30.0, {"test_c": [lost]}),
        ]
        boom = "AssertionError: boom\n\nand more"
        one = [run_line(ok, "passed"), run_line(bad, "failed", boom)]
        two = [run_line(flaky, "failed", "once", at=1), run_line(flaky, "passed", at=2)]
        told = {"a.jsonl": "\n".join(one), "b.jsonl": "\n".join(two)}
        reports = {1: {"a.jsonl": told["a.jsonl"]}, 2: {"b.jsonl": told["b.jsonl"]}}
        codes = {1: 1, 2: 0}
        error = ConnectionError("container lost")

        def ran(number: int, seconds: float) -> Any:
            done = {"shard": number, "code": codes[number], "seconds": seconds}
            output = gzip.compress(f"output {number}\n".encode())
            told = {"reports": reports[number], "output": output}
            # Shard 2 used more cores and memory than a container asks for
            used = {"cores": 2.5 * number, "memory": 9000 * number, "gpu_memory": 512}
            return {**done, **told, **used, "container": f"ta-{number}"}

        workers = mock.MagicMock()
        results = [ran(2, 50.0), error, ran(1, 130.0)]
        runner = workers.return_value.run
        runner.starmap.return_value = results
        runner.get_current_stats.return_value.num_total_runners = 0
        queues = mock.patch.object(test.modal, "Queue").start()
        self.addCleanup(mock.patch.stopall)
        queues.ephemeral.return_value.__enter__.return_value.get_many.return_value = []
        fleet = test.Fleet(workers, workers, APP)
        meter = progress.Meter("L4", Decimal("3.60"))
        asked = run.resources("L4", 4, 16384, test.CORES_PER_GPU, test.MIB_PER_CORE)
        told_all = {"args": ["-v"], "threads": 4}
        with tempfile.TemporaryDirectory() as tmp:
            kept = Path(tmp, "test-1")
            work = (fleet, shards, told_all, kept, meter, asked, [])
            with self.assertLogs(test.log, "DEBUG") as logs:
                with contextlib.redirect_stdout(io.StringIO()) as stdout:
                    self.assertEqual(test.execute(*work), 1)
            saved = {str(p.relative_to(kept)): p.read_text() for p in kept.rglob("*.*")}
        logged = [f"{r.levelname} {plain(r.getMessage())}" for r in logs.records]
        expected = [
            "DEBUG shard 2 took 50 s on container ta-2: exit code 0",
            "DEBUG shard 2 used 5.0 cores, 18000 MiB, and 512 MiB of a GPU",
            f"WARNING flaky: {flaky}",
            "ERROR Modal lost a shard: ConnectionError('container lost')",
            "DEBUG shard 1 took 130 s on container ta-1: exit code 1",
            "DEBUG shard 1 used 2.5 cores, 9000 MiB, and 512 MiB of a GPU",
            f"ERROR failed: {bad}",
            "ERROR   AssertionError: boom",
            f"ERROR shard 1 exited 1: 1 test didn't run, see {kept}/shard-1.log",
            "WARNING 1 shard used more than a container's 4 cores",
            "WARNING shard 2 the most, 5.0 cores: see --cpu",
            "WARNING 1 shard used more than a container's 16 GiB of memory",
            "WARNING shard 2 the most, 17.6 GiB: see --memory",
            "DEBUG on 2 L4: 1 s with no L4",  # where the time went: no container came
            # The summary, which nothing follows: the states that need no look, those
            # that fail the run, the directory and the app's address
            "INFO $0.00 for 5 tests in 1 s:",
            "INFO 1 passed • 1 flaky",
            "INFO 1 FAILED • 2 NOT RUN",
            f"INFO {kept}",
            f"INFO {APP}",
        ]
        self.assertEqual(logged, expected)
        # Of the states, only those that fail the run have a color
        fine, failed = (r.getMessage() for r in logs.records[15:17])
        dot = logger.dim(" • ")
        self.assertEqual(fine, dot.join(["1 passed", "1 flaky"]))
        self.assertEqual(failed, dot.join(map(logger.red, ["1 FAILED", "2 NOT RUN"])))
        # The first failure and the summary ring the bell. The rows that go on under
        # a line have no start of their own: the last two have a name there
        records = list(enumerate(logs.records))
        ringing = [i for i, r in records if getattr(r, "ring", False)]
        self.assertEqual(ringing, [6, 14])
        under = [i for i, r in records if getattr(r, "continued", False)]
        self.assertEqual(under, [10, 12, 15, 16, 17, 18])
        names = [getattr(r, "margin", None) for r in logs.records[15:]]
        self.assertEqual(names, [None, None, "Logs", "Modal"])
        # The document, on stdout: each test that fails the run, in the shards' order,
        # with the first line of what it said and its shard's output, which a shard
        # that Modal lost has none of
        document = json.loads(stdout.getvalue())
        self.assertLessEqual(document.pop("seconds"), 1)
        states = dict.fromkeys((*test.FINE, *test.FAILED, "not_run"), 0)
        states.update(passed=1, flaky=1, failed=1, not_run=2)
        failing = [
            {"nodeid": bad, "outcome": "failed", "message": "AssertionError: boom"},
            {"nodeid": gone, "outcome": "not_run", "message": ""},
            {"nodeid": lost, "outcome": "not_run", "message": ""},
        ]
        outputs = [f"{kept}/shard-1.log"] * 2 + [None]
        failing = [{**row, "log": log} for row, log in zip(failing, outputs)]
        ended = {
            "exit_code": 1,
            "tests": 5,
            "cost_usd": 0.0,
            "outcomes": states,
            "failures": failing,
            "flaky": [flaky],
            "not_collected": [],
            "logs": str(kept),
            "modal": APP,
        }
        self.assertEqual(document, ended)
        self.assertEqual(list(document), list(ended))  # in this order
        files = {"shard-1.log": "output 1\n", "shard-2.log": "output 2\n"}
        kept_reports = {f"reports/{name}": report for name, report in told.items()}
        self.assertEqual(saved, {**files, **kept_reports})

        # Ctrl-C, before a shard is back, while one is awaited or while one that is
        # back is handled: the summary of the shards handled before, without states
        # if there are none, and the Ctrl-C goes on
        def awaited(calls: Any, **options: Any) -> Any:
            yield ran(2, 50.0)
            raise KeyboardInterrupt

        def handled(calls: Any, **options: Any) -> Any:
            yield ran(2, 50.0)
            with mock.patch.object(test, "outcomes", side_effect=KeyboardInterrupt):
                yield ran(1, 130.0)

        none = mock.Mock(side_effect=KeyboardInterrupt)
        one = ["INFO $0.00 for 1 test in 1 s:", "INFO 1 flaky"]
        cases = [
            (none, "no", 5, ["INFO $0.00 for 0 tests in 1 s"]),
            (awaited, 1, 4, one),
            (handled, 2, 4, one),
        ]
        for starmap, used, left, counted in cases:
            runner.starmap = starmap
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp, "out")
                work = (fleet, shards, told_all, out, meter, asked, [])
                with self.assertLogs(test.log, "DEBUG") as logs:
                    with contextlib.redirect_stdout(io.StringIO()) as stdout:
                        with self.assertRaises(KeyboardInterrupt):
                            test.execute(*work)
            logged = [f"{r.levelname} {plain(r.getMessage())}" for r in logs.records]
            warned = f"WARNING stopped by Ctrl-C: {left} of 5 tests did not run"
            self.assertIn(warned, logged)
            where = f"DEBUG on {used} L4: 1 s with no L4"
            stopped = [where, *counted, f"INFO {tmp}/out", f"INFO {APP}"]
            self.assertEqual(logged[-len(stopped) :], stopped)
            # The document of those: none failed, and the exit code is Ctrl-C's
            document = json.loads(stdout.getvalue())
            ended = document["exit_code"], document["tests"], document["failures"]
            self.assertEqual(ended, (common.INTERRUPTED, 5 - left, []))
            self.assertEqual(document["flaky"], [flaky] * (5 - left))
            self.assertFalse(any(getattr(r, "ring", False) for r in logs.records))
        # Every state a test can end in, in the summary's order
        d, again = "test/test_d.py::D::test_", "test/test_d.py::D::test_flaky"
        ended = ["passed", "xfailed", "skipped", *test.FAILED]
        lines = [run_line(d + state, state) for state in ended]
        lines += [run_line(again, "failed"), run_line(again, "passed", at=1)]
        reports[1] = {"d.jsonl": "\n".join(lines)}
        runner.starmap = mock.Mock(return_value=[ran(1, 9.0)])
        sent = [d + state for state in (*ended, "flaky", "not_run")]
        shards = [test.Shard(60.0, {"test_d": sent})]
        with tempfile.TemporaryDirectory() as tmp:
            # A file that couldn't be collected is in the document as well
            broken = ["test/test_e.py"]
            work = (fleet, shards, told_all, Path(tmp, "out"), meter, asked)
            with self.assertLogs(test.log, "INFO") as logs:
                with contextlib.redirect_stdout(io.StringIO()) as stdout:
                    self.assertEqual(test.execute(*work, broken), 1)
        document = json.loads(stdout.getvalue())
        self.assertEqual(document["outcomes"], dict.fromkeys(states, 1))
        failed = [failure["outcome"] for failure in document["failures"]]
        self.assertEqual(failed, [*test.FAILED, "not_run"])
        self.assertEqual(document["not_collected"], broken)
        summary = [
            "$0.00 for 10 tests in 1 s:",
            "1 passed • 1 flaky • 1 xfailed • 1 skipped",
            "1 FAILED • 1 ERROR • 1 CRASHED • 1 TIMED OUT • 1 XPASSED • 1 NOT RUN",
        ]
        self.assertEqual([plain(r.getMessage()) for r in logs.records[-5:-2]], summary)

    def test_run_shard(self) -> None:
        one, two = "test/test_a.py::A::test_one", "test/test_a.py::A::test_two"
        three = "test/nn/test_b.py::B::test_three"
        tests = {"test_a": [one, two], "nn/test_b": [three]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "test").mkdir()
            (root / "test/run_test.py").write_text(RUN_TEST)
            there = {"ROOT": str(root), "DISABLED": "print('fetched', flush=True)"}
            modal_sets = {"PYTHONPATH": "/pkg/:/root/", "MODAL_TASK_ID": "ta-9"}
            # As many threads as the container has cores, for each library
            modal_sets |= {"OMP_NUM_THREADS": "64", "OPENBLAS_NUM_THREADS": "64"}
            there["TELL_SECONDS"] = 0.1
            there["GPU_MEMORY"] = "echo 512 4096"  # stands in for nvidia-smi
            queues = mock.patch.object(worker.modal, "Queue")
            with mock.patch.multiple(worker, **there), queues as queue:
                with mock.patch.dict(os.environ, modal_sets):
                    started = worker.Worker()
                    # Single-process shard with 5 threads and 3 concurrent slots
                    ran = started.run(3, tests, "qu-1", 5, ["-k", "x"], slots=3)
                    # The container says on the queue that it starts the shard, in
                    # which of its slots, and then how far its test files are: one
                    # test of test_a has ended, test_a is still running with test_two
                    # in flight, and nn/test_b finished
                    queue.from_id.assert_called_once_with("qu-1")
                    put = queue.from_id.return_value.put
                    said = [call.args[0] for call in put.call_args_list]
                    self.assertEqual(said[0], (3, "ta-9", 1, {}, {}))
                    running = {"test_a": worker.identity(two)}
                    self.assertEqual(said[-1], (3, "ta-9", 1, {"test_a": 1}, running))
                    put.assert_called_with(said[-1], block=False)
                    # A shard has the lowest slot that no shard beside it has: the
                    # one this shard had, and again the one that a shard leaves
                    with contextlib.ExitStack() as beside:
                        with worker.slot() as left:
                            taken = left, beside.enter_context(worker.slot())
                            self.assertEqual(taken, (1, 2))
                        with worker.slot() as freed:
                            self.assertEqual(freed, 1)
                    # One that hangs is given up on, with every process it started,
                    # and one that can't say how far it is runs all the same
                    put.side_effect = ConnectionError("no queue")
                    with mock.patch.object(worker, "GIVE_UP_SECONDS", 2):
                        hung = started.run(4, tests, "qu-1", 5, ["--hang"])
        self.assertEqual((ran["shard"], ran["code"], ran["container"]), (3, 3, "ta-9"))
        printed = gzip.decompress(ran["output"]).decode().splitlines()
        self.assertEqual((printed[0], printed[-1], len(printed)), ("fetched", "ran", 6))
        self.assertGreater(ran["seconds"], 0)
        # What the shard used: memory is the machine's, as a container reads its own
        self.assertGreater(ran["memory"], 0)
        self.assertGreaterEqual(ran["cores"], 0)
        self.assertEqual(ran["gpu_memory"], 4096)
        launched = json.loads(ran["reports"]["test_a-1.report.jsonl"])
        ours, theirs = launched["argv"][:6], launched["argv"][6:]
        reports = ours.pop(2).removeprefix("--save-torchci-reports=")
        self.assertEqual(Path(reports).name, "reports")
        named = ["--keep-going", "--pipe-logs", "-i", "test_a", "nn/test_b"]
        self.assertEqual(ours, named)
        ids = theirs.pop(1).removeprefix("--nodeid-file=")
        self.assertEqual(Path(ids).parent, Path(reports).parent)
        lists = [
            "--",
            "-p",
            "no:prune_skips_plugin",
            "--import-slow-tests",
            "--import-disabled-tests",
            "-k",
            "x",
        ]
        self.assertEqual(theirs, lists)
        self.assertEqual(launched["ids"], "\n".join([one, two, three]))
        self.assertEqual((launched["cwd"], launched["PYTHONPATH"]), (str(root), None))
        # run_test.py runs serially with NUM_PARALLEL_PROCS=slots, and every
        # library gets the requested thread count
        sized = launched["sized"]
        self.assertEqual(sized.pop("PYTORCH_TEST_RUN_EVERYTHING_IN_SERIAL"), "1")
        self.assertEqual(sized.pop("NUM_PARALLEL_PROCS"), "3")
        libraries = {"OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"}
        self.assertLessEqual(libraries, sized.keys())
        self.assertEqual(set(sized.values()), {"5"})
        hung_launched = json.loads(hung["reports"]["test_a-1.report.jsonl"])
        self.assertNotIn("NUM_PARALLEL_PROCS", hung_launched["sized"])
        self.assertEqual((hung["shard"], hung["code"]), (4, None))
        # A container fetches CI's list of disabled tests once
        self.assertNotIn(b"fetched", gzip.decompress(hung["output"]))
        left = hung_launched["child"]
        deadline = time.monotonic() + 60
        while Path(f"/proc/{left}").exists():  # the kernel takes a moment to end it
            self.assertLess(time.monotonic(), deadline, "the shard's process lives on")
            time.sleep(0.01)

    def test_sharded(self) -> None:
        start = test.START_SECONDS
        timed = {
            # Two slow tests and four short ones: LPT spreads the two slow ones
            "big": [
                ("big::slow1", 90.0),
                ("big::slow2", 90.0),
                ("big::s1", 30.0),
                ("big::s2", 30.0),
                ("big::s3", 30.0),
                ("big::s4", 30.0),
            ],
            "small_a": [("small_a::0", 20.0)],
            "small_b": [("small_b::0", 25.0)],
            "solo": [("solo::0", 15.0), ("solo::1", 15.0)],
            "huge": [("huge::0", 400.0)],
        }
        serial = {"big": {"big::s4"}}
        shards = test.sharded(
            timed,
            ["solo"],
            serial,
            slots=10,
            starts={"big": 20.0},
            solo_slots=4,
        )
        # Every test appears in exactly one shard
        all_ids = [nid for shard in shards for nid in shard.nodeids()]
        expected_ids = [nid for tests in timed.values() for nid, _ in tests]
        self.assertCountEqual(all_ids, expected_ids)
        # Pools are cleanly separated: solo gets alone+serial, pool gets the rest
        by_pool: dict[str, set[str]] = {"pool": set(), "solo": set()}
        for shard in shards:
            for ids in shard.tests.values():
                by_pool[shard.pool].update(ids)
        self.assertEqual(by_pool["solo"], {"solo::0", "solo::1", "big::s4"})
        self.assertEqual(
            by_pool["pool"],
            {
                "huge::0",
                "big::slow1",
                "big::slow2",
                "big::s1",
                "big::s2",
                "big::s3",
                "small_a::0",
                "small_b::0",
            },
        )
        # Longest shard first (LPT)
        self.assertEqual(shards[0].tests, {"huge": ["huge::0"]})
        self.assertEqual(round(shards[0].seconds, 1), round(400.0 + start, 1))
        # Startup-aware sizing: big has start=20s -> goal=max(90, 3*20)=90s, body=270s
        # -> 3 shards (under slots=10), and LPT puts slow1 and slow2 in DIFFERENT shards
        big_pool = [s for s in shards if s.pool == "pool" and "big" in s.tests]
        self.assertEqual(len(big_pool), 3)
        slow1_shard = next(
            i for i, s in enumerate(big_pool) if "big::slow1" in s.tests["big"]
        )
        slow2_shard = next(
            i for i, s in enumerate(big_pool) if "big::slow2" in s.tests["big"]
        )
        self.assertNotEqual(slow1_shard, slow2_shard)

        # Ceiling binds mildly: 1000 s total across 4 slots -> stays in 1 wave (4 shards
        # of ~250 s <= 600 s) instead of spilling into a 2nd wave
        heavy = {"f": [(f"f::t{i}", 10.0) for i in range(100)]}
        bound = test.sharded(heavy, [], {}, slots=4, starts={"f": 20.0})
        self.assertEqual(len(bound), 4)
        self.assertEqual(
            test.wall_seconds(bound, cap=2, procs=2), round(bound[0].seconds)
        )

        # Ceiling binds heavily: 2000 s across 2 slots (> 2 * 600 s) -> 2 waves (4 shards)
        # and wall_seconds accounts for both waves
        very_heavy = {"f": [(f"f::t{i}", 20.0) for i in range(100)]}
        multi = test.sharded(very_heavy, [], {}, slots=2, starts={"f": 10.0})
        self.assertEqual(len(multi), 4)
        self.assertGreater(
            test.wall_seconds(multi, cap=1, procs=2), round(multi[0].seconds)
        )

        # Mixed big + small files under a binding ceiling: small files must never starve
        # the big file into exceeding MAX_BOUND_SHARD_SECONDS + startup, and small-file
        # packing fits within the 50-slot 1-wave budget
        mixed = {
            "big": [(f"big::t{i}", 10.0) for i in range(900)],
            **{f"small_{i}": [(f"small_{i}::t0", 90.0)] for i in range(50)},
        }
        mixed_shards = test.sharded(mixed, [], {}, slots=50, starts={"big": 20.0})
        self.assertLessEqual(len(mixed_shards), 50)
        self.assertLessEqual(
            max(s.seconds for s in mixed_shards),
            test.MAX_BOUND_SHARD_SECONDS + 20.0,
        )

        # Many tiny files under a binding ceiling pack into the 20-slot wave budget
        tiny = {f"t{i}": [(f"t{i}::0", 2.0)] for i in range(500)}
        tiny_shards = test.sharded(tiny, [], {}, slots=20)
        self.assertLessEqual(len(tiny_shards), 20)

        # Splitting a file preserves collected order inside each shard (no class thrash)
        ordered = [
            ("f::A::t1", 10.0),
            ("f::A::t2", 50.0),
            ("f::B::t1", 40.0),
            ("f::B::t2", 20.0),
        ]
        packed = test._pack_file("f", ordered, 5.0, 2)
        self.assertEqual(
            [ids for _, _, ids in packed],
            [["f::A::t1", "f::A::t2"], ["f::B::t1", "f::B::t2"]],
        )

    def test_run_shard_retry_missing_target(self) -> None:
        # When a multi-target narrowed shard hits pytest 'ERROR: not found:',
        # Worker.run retries without --pytest-single-test so valid siblings run
        good = "test/test_a.py::A::test_good"
        missing = "test/test_a.py::A::test_missing"
        tests = {"test_a": [good, missing]}
        stub = (
            "import json, pathlib, sys\n"
            "args = sys.argv[1:]\n"
            "reports = pathlib.Path(next(a.split('=', 1)[1] for a in args if a.startswith('--save-torchci-reports=')))\n"
            "reports.mkdir(parents=True, exist_ok=True)\n"
            "if '--pytest-single-test' in args:\n"
            "    print('collecting ... ERROR: not found: /pytorch/test/test_a.py::A::test_missing', flush=True)\n"
            "    sys.exit(1)\n"
            "line = json.dumps({'type': 'run', 'file': 'test/test_a.py', 'suite': 'A', 'case_name': 'test_good', 'outcome': 'passed', 'outcome_summary': '', 'started_at': 1, 'rerun_number': 0})\n"
            "(reports / 'test_a.jsonl').write_text(line + '\\n')\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "test").mkdir()
            (root / "test/run_test.py").write_text(stub)
            there = {"ROOT": str(root), "TELL_SECONDS": 0.1, "GPU_MEMORY": "true"}
            with (
                mock.patch.multiple(worker, **there),
                mock.patch.object(worker.modal, "Queue"),
            ):
                started = worker.Worker()
                started.fetched = True
                ran = started.run(1, tests, "qu-1", 2, [])
        self.assertEqual(ran["code"], 0)
        out_text = gzip.decompress(ran["output"]).decode()
        self.assertIn(
            "ERROR: not found: /pytorch/test/test_a.py::A::test_missing", out_text
        )
        self.assertIn("retrying without --pytest-single-test", out_text)
        verdicts = test.outcomes(ran["reports"], [good, missing])
        self.assertEqual(verdicts[good][0], "passed")
        self.assertEqual(verdicts[missing][0], "not_run")

    def test_run_pools(self) -> None:
        # Distinct pool and collector dispatch concurrently; pool shards get slots=procs
        # (for NUM_PARALLEL_PROCS) while solo shards omit it; procs==1 merges into one
        # starmap so meter never double-counts containers
        queues = mock.patch.object(test.modal, "Queue").start()
        mock.patch.object(progress, "POLL_SECONDS", 0.01).start()
        self.addCleanup(mock.patch.stopall)
        queues.ephemeral.return_value.__enter__.return_value.get_many.return_value = []

        def make_cls(cid: str) -> mock.MagicMock:
            cls = mock.MagicMock()
            stats = mock.Mock(num_total_runners=2)
            run_fn = cls.return_value.run
            run_fn.get_current_stats.return_value = stats

            def starmap(calls: Any, **_: Any) -> Iterator[worker.Ran]:
                for number, *_ in calls:
                    yield {
                        "shard": number,
                        "code": 0,
                        "reports": {},
                        "output": gzip.compress(b""),
                        "seconds": 1.0,
                        "container": cid,
                        "cores": 1.0,
                        "memory": 1024,
                        "gpu_memory": 0,
                    }

            run_fn.starmap.side_effect = starmap
            return cls

        shards = [
            test.Shard(10.0, {"a": ["a::1"]}, "pool"),
            test.Shard(5.0, {"b": ["b::1"]}, "solo"),
        ]
        pool_cls, solo_cls = make_cls("c-pool"), make_cls("c-solo")
        meter = progress.Meter("L4", Decimal("1.00"))
        state = progress.Running(meter, shards, max_containers=4, procs=2)
        got = list(test.run(test.Fleet(solo_cls, pool_cls, ""), {"threads": 4}, state))
        self.assertEqual(
            {r["shard"] for r in got if not isinstance(r, Exception)}, {1, 2}
        )
        self.assertEqual(pool_cls.return_value.run.starmap.call_count, 1)
        self.assertEqual(solo_cls.return_value.run.starmap.call_count, 1)
        self.assertEqual(
            pool_cls.return_value.run.starmap.call_args.kwargs["kwargs"],
            {"threads": 4, "slots": 2},
        )
        self.assertEqual(
            solo_cls.return_value.run.starmap.call_args.kwargs["kwargs"],
            {"threads": 4},
        )

        # When pool is collector (procs==1), both shards go through one starmap
        same_cls = make_cls("c-same")
        meter2 = progress.Meter("L4", Decimal("1.00"))
        state2 = progress.Running(meter2, shards, max_containers=4, procs=1)
        got2 = list(
            test.run(test.Fleet(same_cls, same_cls, ""), {"threads": 4}, state2)
        )
        self.assertEqual(
            {r["shard"] for r in got2 if not isinstance(r, Exception)}, {1, 2}
        )
        self.assertEqual(same_cls.return_value.run.starmap.call_count, 1)
        self.assertEqual(
            same_cls.return_value.run.starmap.call_args.kwargs["kwargs"],
            {"threads": 4},
        )
        self.assertLessEqual(meter2.containers, 2)

        # times.fetch surfaces unexpected exceptions inside query() as a warning
        with (
            mock.patch.object(times, "query", side_effect=ValueError("truncated json")),
            self.assertLogs(times.log, "WARNING") as logs,
        ):
            self.assertEqual(times.fetch({"test/a.py": 10}, "NVIDIA L4", 1), {})
        self.assertIn("truncated json", logs.records[0].getMessage())

    def test_named_test_classification_and_targeting(self) -> None:
        # prune_targets deduplicates and removes targets subsumed by broader ones
        self.assertEqual(
            test.prune_targets(["test/a.py::Cls::test_1", "test/a.py"]),
            ["test/a.py"],
        )
        self.assertEqual(
            test.prune_targets(["test/a.py::Cls::test_1", "test/a.py::Cls"]),
            ["test/a.py::Cls"],
        )
        self.assertEqual(
            test.prune_targets(["test/a.py::Cls::test_1", "test/a.py::Cls::test_10"]),
            ["test/a.py::Cls::test_1", "test/a.py::Cls::test_10"],
        )
        self.assertEqual(
            test.prune_targets(["test/a.py::Cls", "test/a.py::ClsExtended"]),
            ["test/a.py::Cls", "test/a.py::ClsExtended"],
        )
        self.assertEqual(
            test.prune_targets(["test/a.py::Cls::test_1[x]", "test/a.py::Cls::test_1"]),
            ["test/a.py::Cls::test_1"],
        )

        # is_qualified_test distinguishes concrete tests from files and classes
        qualified = [
            "test/profiler/test_cuspy.py::TestCuspyRecordsCUDA::test_cuspy_external_correlation_not_started",
            "test/test_nn.py::TestNN::testBroadcast",
            "test/test_nn.py::Outer::Inner::test_nested",
            "test/test_foo.py::test_standalone",
            "test/test_foo.py::test_standalone[1]",
            "test/test_nn.py::TestNN::test_param[a::b]",
        ]
        not_qualified = [
            "test/test_ops.py",
            "test/test_serialization.py::TestSerialization",
            "test/test_nn.py::Outer::Inner",
        ]
        for nid in qualified:
            with self.subTest(qualified=nid):
                self.assertTrue(test.is_qualified_test(nid))
        for nid in not_qualified:
            with self.subTest(not_qualified=nid):
                self.assertFalse(test.is_qualified_test(nid))

        # filters_tests catches filtering flags without flagging formatting/debug flags
        for args in [
            ["-k", "linear"],
            ["-klinear"],
            ["-m", "not slow"],
            ["-p", "my_plugin"],
            ["--deselect=test/a.py::test_x"],
            ["--hw-classification", "CUDA"],
            ["--lf"],
        ]:
            with self.subTest(filters=args):
                self.assertTrue(test.filters_tests(args))
        for args in [
            [],
            ["-s", "-vv"],
            ["--tb=short", "-x"],
            ["-rfEX"],
            ["-rp"],
            ["--pdb"],
        ]:
            with self.subTest(non_filters=args):
                self.assertFalse(test.filters_tests(args))

        # partition splits direct fully-qualified tests from files needing collection
        cuspy = "test/profiler/test_cuspy.py::TestCuspyRecordsCUDA::test_cuspy_external_correlation_not_started"
        ser = "test/test_serialization.py::TestSerialization"
        ops = "test/test_ops.py"
        # pytest.mark.parametrize file: unbracketed needs collect, bracketed is direct
        transforms_unbracketed = (
            "test/distributions/test_transforms.py::test_inv_shape_cache"
        )
        transforms_bracketed = f"{transforms_unbracketed}[ExpTransform]"
        asked = {
            "profiler/test_cuspy": [cuspy],
            "test_serialization": [ser],
            "test_ops": [ops],
            "distributions/test_transforms": [transforms_unbracketed],
        }
        direct, to_collect = test.partition(asked, ["-s", "-v"])
        self.assertEqual(direct, {"profiler/test_cuspy": [cuspy]})
        self.assertEqual(
            to_collect,
            {
                "test_serialization": [ser],
                "test_ops": [ops],
                "distributions/test_transforms": [transforms_unbracketed],
            },
        )
        # Bracketed id in a pytest-parametrized file is direct
        direct_br, to_collect_br = test.partition(
            {"distributions/test_transforms": [transforms_bracketed]}, []
        )
        self.assertEqual(
            direct_br, {"distributions/test_transforms": [transforms_bracketed]}
        )
        self.assertEqual(to_collect_br, {})
        # Filtering pytest args force collection even for fully qualified ids
        direct_f, to_collect_f = test.partition(
            {"profiler/test_cuspy": [cuspy]}, ["-k", "foo"]
        )
        self.assertEqual(direct_f, {})
        self.assertEqual(to_collect_f, {"profiler/test_cuspy": [cuspy]})

        # worker.narrow_targets selects exact ids for small single-file shards,
        # single class for large single-class shards, and empty otherwise
        self.assertEqual(
            worker.narrow_targets({"profiler/test_cuspy": [cuspy]}),
            [cuspy.removeprefix("test/")],
        )
        self.assertEqual(
            worker.narrow_targets(
                {"a": ["test/a.py::A::test_1"], "b": ["test/b.py::B::test_2"]}
            ),
            [],
        )
        many_same = [
            f"test/test_serialization.py::TestSerialization::test_{i}"
            for i in range(100)
        ]
        self.assertEqual(
            worker.narrow_targets({"test_serialization": many_same}),
            ["test_serialization.py::TestSerialization"],
        )
        many_mixed = [*many_same, "test/test_serialization.py::TestOther::test_0"]
        self.assertEqual(worker.narrow_targets({"test_serialization": many_mixed}), [])

        # worker.listing appends --pytest-single-test per scoped target
        cmd = worker.listing(
            "test_serialization",
            ["-v"],
            "/tmp/ser",
            ["test/test_serialization.py::TestSerialization"],
        )
        self.assertIn("--pytest-single-test", cmd)
        idx = cmd.index("--pytest-single-test")
        self.assertEqual(cmd[idx + 1], "test_serialization.py::TestSerialization")
        # Without targets, no --pytest-single-test
        plain_cmd = worker.listing("test_ops", [], "/tmp/ser")
        self.assertNotIn("--pytest-single-test", plain_cmd)

        # Worker.sync does not invoke allows() until collect() runs
        with tempfile.NamedTemporaryFile() as nothing:
            with (
                mock.patch.multiple(
                    worker,
                    ROOT=str(REPO_ROOT),
                    CHANGES=nothing.name,
                    DELETED=nothing.name,
                ),
                mock.patch.object(
                    worker,
                    "allows",
                    return_value={"alone": [], "runs": []},
                ) as mock_allows,
                mock.patch.object(worker, "fetch_disabled", return_value=True),
            ):
                w = worker.Worker()
                w.sync()
                mock_allows.assert_not_called()

        # Worker.run passes --pytest-single-test for single-file targeted shard
        single = "test/test_a.py::A::test_one"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "test").mkdir()
            (root / "test/run_test.py").write_text(RUN_TEST)
            there = {
                "ROOT": str(root),
                "DISABLED": "print('fetched', flush=True)",
                "TELL_SECONDS": 0.1,
                "GPU_MEMORY": "echo 512",
            }
            with (
                mock.patch.multiple(worker, **there),
                mock.patch.object(worker.modal, "Queue"),
            ):
                w = worker.Worker()
                ran = w.run(1, {"test_a": [single]}, "qu-1", 4, [])
        launched = json.loads(ran["reports"]["test_a-1.report.jsonl"])
        self.assertIn("--pytest-single-test", launched["argv"])
        idx = launched["argv"].index("--pytest-single-test")
        self.assertEqual(launched["argv"][idx + 1], "test_a.py::A::test_one")
        self.assertIn("-p", launched["argv"])
        self.assertIn("no:prune_skips_plugin", launched["argv"])


if __name__ == "__main__":
    run_tests()
