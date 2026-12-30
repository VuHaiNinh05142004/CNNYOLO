from pathlib import Path


def test_canonical_dac_source_contains_expected_replacements():
    src = Path(__file__).parents[1] / "src" / "fabric_common" / "dac_build.py"
    text = src.read_text(encoding="utf-8")
    assert "ADOWN_IDX" in text
    assert "C2FCIB_IDX" in text
    assert "CGDF_IDX" in text
    assert "AMDOWN_IDX" not in text


def test_paper_source_revision_is_present():
    src = Path(__file__).parents[1] / "src" / "fabric_common" / "fabric_paper_models.py"
    text = src.read_text(encoding="utf-8")
    assert "fabric-paper-reimpl-v3-fd-dtm" in text
    assert "FD-YOLO-reimpl" in text
    assert "DTM-YOLO-reimpl" in text
