"""303p (asked 2026-12-04): local files and folders at the repository root are
ignored, after a "git add -A" committed and pushed them with 303n. Root only,
so that tracked folders of the same name further down (src/sql/) stay tracked."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ("/.virtual_documents/", "/dark_number_study/", "/mnt/", "/output/", "/sql/",
         "/aisql.txt", "/ideas.txt", "/Propagate-GitChanges.ps1", "/start_application.ps1")


def test_the_local_paths_are_ignored_at_the_root_only():
    lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    for pattern in LOCAL:
        assert pattern in lines, pattern
    assert ".env" in lines


def test_no_tracked_file_is_under_these_paths():
    # Only 303p's own paths: tracked files ignored by older lines (such as the
    # tests/fixtures/*.sav models) are not this revision's concern.
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a Git working copy")
    tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout.splitlines()
    hits = [path for path in tracked for pattern in LOCAL
            if (path.startswith(pattern[1:]) if pattern.endswith("/") else path == pattern[1:])]
    assert hits == []


def test_the_template_and_the_prediction_script_stay_tracked():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a Git working copy")
    for path in ("start_application_template.ps1", "src/sql/CreatePredictionTables.sql.txt"):
        ignored = subprocess.run(["git", "check-ignore", "-q", "--no-index", path], cwd=ROOT)
        assert ignored.returncode == 1, path                 # 1: not ignored
