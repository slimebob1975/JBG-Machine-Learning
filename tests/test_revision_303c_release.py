"""303c: version 0.21.0, and the metadata transfer never changes its source file."""
import hashlib
from pathlib import Path

from JBGMetadataStore import MetadataStoreSettings
from JBGMetadataTransfer import transfer
from test_revision_303b_metadata_transfer import filled

ROOT = Path(__file__).resolve().parents[1]


def test_version_and_changelog():
    from JBGVersion import APP_VERSION
    assert tuple(map(int, APP_VERSION.split("."))) >= (0, 21, 0)
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert changelog.index("## Version 0.21.0") < changelog.index("## Version 0.20.4")


def test_the_source_file_is_byte_for_byte_unchanged(tmp_path):
    source, _ = filled(tmp_path / "source.sqlite")
    digest = lambda: hashlib.sha256(source.sqlite_path.read_bytes()).hexdigest()
    before, modified = digest(), source.sqlite_path.stat().st_mtime_ns
    target = MetadataStoreSettings(sqlite_path=tmp_path / "target.sqlite")
    transfer(source, target)                                   # compare
    assert transfer(source, target, copy=True).copied          # copy
    assert digest() == before
    assert source.sqlite_path.stat().st_mtime_ns == modified
