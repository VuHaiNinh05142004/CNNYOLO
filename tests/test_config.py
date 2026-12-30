from pathlib import Path

from fabric_common.config import CONFIG_DIR, CONFIG_VERSION, PROJECT_ROOT, ULTRALYTICS_PIN
from fabric_common.experiment_config import load_profiles, resolve


def test_repository_layout_and_configs_exist():
    assert PROJECT_ROOT.name == "CNNYOLO-Git"
    assert CONFIG_VERSION == "train_v1"
    for name in ("experiments.yaml", "project.yaml", "class_map_v1.yaml", "train_v1.yaml", "aug_v1.yaml"):
        assert (CONFIG_DIR / name).exists(), name


def test_profiles_resolve_to_typed_experiment():
    profiles = load_profiles()
    assert "yolo11n_main" in profiles
    exp = resolve("dac_yolo_main")
    assert exp.model == "DAC-YOLO"
    assert exp.seed == 42
    assert isinstance(exp.batch_ladder, tuple)


def test_canonical_ultralytics_pin_is_explicit():
    assert ULTRALYTICS_PIN == "8.4.226"
