import json

from fabric_common.checkpoint_audit import scan_checkpoints


def test_checkpoint_scan_is_safe_when_no_weights_are_present(tmp_path):
    assert scan_checkpoints(tmp_path) == []


def test_checkpoint_scan_finds_pt_files(tmp_path):
    p = tmp_path / "weights" / "best.pt"
    p.parent.mkdir()
    p.write_bytes(b"not a torch checkpoint")
    rows = scan_checkpoints(tmp_path)
    assert len(rows) == 1
    assert rows[0]["exists"] is True
    assert rows[0]["load_status"] == "unavailable"
    assert len(rows[0]["sha256"]) == 64
