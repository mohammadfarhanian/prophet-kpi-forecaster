import hashlib

import pytest

from scripts.verify_evidence import verify_manifest


def test_manifest_detects_modified_artifact(tmp_path):
    artifact = tmp_path / "sample.csv"
    artifact.write_bytes(b"value\n1\n")
    checksum = hashlib.sha256(artifact.read_bytes()).hexdigest()
    (tmp_path / "SHA256SUMS").write_text(f"{checksum}  sample.csv\n")
    assert verify_manifest(tmp_path) == 1
    artifact.write_bytes(b"value\n2\n")
    with pytest.raises(ValueError, match="manifest mismatch"):
        verify_manifest(tmp_path)


def test_manifest_detects_unlisted_artifact(tmp_path):
    artifact = tmp_path / "sample.csv"
    artifact.write_bytes(b"value\n1\n")
    checksum = hashlib.sha256(artifact.read_bytes()).hexdigest()
    (tmp_path / "SHA256SUMS").write_text(f"{checksum}  sample.csv\n")
    (tmp_path / "extra.txt").write_text("unexpected")
    with pytest.raises(ValueError, match="manifest mismatch"):
        verify_manifest(tmp_path)
