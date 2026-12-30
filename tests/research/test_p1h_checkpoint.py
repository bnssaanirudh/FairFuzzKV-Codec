"""Tests for the P1H notebook's interval checkpointing.

The notebook only runs on a Colab GPU runtime, so the snapshot logic is
exercised here against a temporary directory. A snapshot that silently skips a
file, leaves a partial ZIP behind, or prunes the wrong archive would otherwise
only be discovered after a runtime had already been lost.
"""

from __future__ import annotations

import ast
import hashlib
import json
import pathlib
import time
import zipfile

import pytest

NOTEBOOK = (
    pathlib.Path(__file__).resolve().parents[2]
    / "research"
    / "p1"
    / "FairFuzzKV_P1H_Official_Upstream_LongBench_Final.ipynb"
)
CONFIG_CELL = 2
SENTINEL = "CHECKPOINT_MIN="


def _notebook() -> dict:
    return json.loads(NOTEBOOK.read_text())


def _checkpoint_namespace(out_dir: pathlib.Path) -> dict:
    """Execute only the checkpoint section of the configuration cell.

    The rest of that cell imports torch and mounts Drive, neither of which
    exists here, so the section is sliced at its sentinel and the Drive branch
    is disabled rather than reimplemented.
    """
    source = "".join(_notebook()["cells"][CONFIG_CELL]["source"])
    body = source[source.index(SENTINEL) :]
    body = body.replace("if SAVE_TO_DRIVE:", "if False:")
    namespace = {
        "time": time,
        "zipfile": zipfile,
        "json": json,
        "Path": pathlib.Path,
        "sha": lambda payload: hashlib.sha256(payload).hexdigest(),
        "SAVE_TO_DRIVE": False,
        "OUT": out_dir,
        "print": lambda *a, **k: None,
    }
    exec(compile(body, "<p1h-config-cell>", "exec"), namespace)
    return namespace


@pytest.fixture
def results(tmp_path: pathlib.Path) -> pathlib.Path:
    out = tmp_path / "P1H_0123456789abcdef"
    out.mkdir()
    return out


def test_every_code_cell_parses() -> None:
    failures = []
    for index, cell in enumerate(_notebook()["cells"]):
        if cell["cell_type"] != "code":
            continue
        try:
            ast.parse("".join(cell["source"]))
        except SyntaxError as exc:  # pragma: no cover - reported via assert
            failures.append((index, str(exc)))
    assert not failures, failures


def test_cadence_is_within_the_requested_window() -> None:
    source = "".join(_notebook()["cells"][CONFIG_CELL]["source"])
    line = next(ln for ln in source.splitlines() if ln.startswith(SENTINEL))
    minutes = int(line.split("=")[1].split("#")[0].strip())
    assert 60 <= minutes <= 120, f"cadence {minutes} min is outside the 1-2 hour requirement"


def test_nothing_to_snapshot_is_not_an_error(results: pathlib.Path) -> None:
    checkpoint = _checkpoint_namespace(results)["checkpoint"]
    assert checkpoint(force=True) is None


def test_interval_is_respected_until_forced(results: pathlib.Path) -> None:
    namespace = _checkpoint_namespace(results)
    (results / "test.jsonl").write_text('{"id": "a", "status": "ok"}\n')
    assert namespace["checkpoint"]() is None
    assert namespace["checkpoint"](force=True) is not None


def test_snapshot_is_complete_and_verified(results: pathlib.Path) -> None:
    namespace = _checkpoint_namespace(results)
    (results / "test.jsonl").write_text('{"id": "a", "status": "ok"}\n')
    (results / "config.json").write_text('{"protocol": "P1H-v1"}')
    (results / "scratch.jsonl.tmp").write_text("transient")

    destination = namespace["checkpoint"](force=True)
    assert destination is not None and destination.exists()

    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None
        names = set(archive.namelist())
        assert "scratch.jsonl.tmp" not in names, "in-flight temp files must not enter evidence"
        checks = json.loads(archive.read("checksums.json"))
        assert set(checks) == {"test.jsonl", "config.json"}
        for name, expected in checks.items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == expected

    assert not list(namespace["SNAP"].glob("*.tmp")), "partial archive left behind"


def test_snapshots_do_not_become_evidence(results: pathlib.Path) -> None:
    """A snapshot must not be picked up by the next snapshot or the final export."""
    namespace = _checkpoint_namespace(results)
    (results / "test.jsonl").write_text('{"id": "a", "status": "ok"}\n')
    namespace["checkpoint"](force=True)

    exported = [
        p
        for p in results.iterdir()
        if p.is_file() and p.name != "checksums.json" and not p.name.endswith(".tmp") and p.suffix != ".zip"
    ]
    assert {p.name for p in exported} == {"test.jsonl"}

    second = namespace["checkpoint"](force=True)
    with zipfile.ZipFile(second) as archive:
        assert not [n for n in archive.namelist() if n.endswith(".zip")]


def test_retention_prunes_oldest_only(results: pathlib.Path) -> None:
    namespace = _checkpoint_namespace(results)
    (results / "test.jsonl").write_text('{"id": "a", "status": "ok"}\n')

    written = []
    for _ in range(namespace["KEEP_SNAPSHOTS"] + 3):
        time.sleep(1.05)  # snapshot names carry whole-second UTC stamps
        written.append(namespace["checkpoint"](force=True).name)

    kept = sorted(p.name for p in namespace["SNAP"].glob("P1H_*.zip"))
    assert len(kept) == namespace["KEEP_SNAPSHOTS"]
    assert kept == sorted(written)[-namespace["KEEP_SNAPSHOTS"] :], "pruning must drop the oldest"


def test_test_loop_checkpoints_on_cadence_and_at_model_boundaries() -> None:
    """The snapshot calls must stay wired into the run loop."""
    loop = "".join(_notebook()["cells"][9]["source"])
    assert "checkpoint()" in loop, "no cadence snapshot inside the test loop"
    assert loop.count("checkpoint(force=True)") >= 2, "missing forced snapshot at a model boundary"
