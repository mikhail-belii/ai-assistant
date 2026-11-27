import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

from assistant.harness import JsonlTracer


def test_jsonl_tracer_prunes_only_old_traces(tmp_path: Path) -> None:
    tracer = JsonlTracer(tmp_path / "traces")
    old = tracer.path_for("old")
    recent = tracer.path_for("recent")
    old.write_text("{}\n", encoding="utf-8")
    recent.write_text("{}\n", encoding="utf-8")

    cutoff = datetime.now(UTC) - timedelta(days=14)
    stale = (cutoff - timedelta(days=1)).timestamp()
    os.utime(old, (stale, stale))

    assert tracer.prune(cutoff) == 1
    assert not old.exists()
    assert recent.exists()
