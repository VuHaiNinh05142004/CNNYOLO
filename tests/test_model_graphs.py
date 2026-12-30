import pytest


def test_paper_graphs_build_and_apply_surgery(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from fabric_common import fabric_paper_models as paper
    from fabric_common.paper_build import variant_yaml
    from ultralytics.nn.tasks import DetectionModel, yaml_model_load

    for variant in ("FD", "DTM"):
        path = variant_yaml(variant, tmp_path)
        cfg = yaml_model_load(str(path))
        model = DetectionModel(cfg, nc=4, verbose=False)
        changes = paper.surgery(model, cfg["dac"], verbose=False)
        assert len(model.model) > 0
        assert changes
