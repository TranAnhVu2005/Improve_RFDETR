"""Focused unit tests for RF-DETR-M v3 (Post-Projector ASPP + EIoU)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml

from training import rfdetr_v3_patch as v3_patch

ROOT = Path(__file__).resolve().parents[1]


def test_validate_features_and_dilations() -> None:
    assert v3_patch.validate_features(None) == {"aspp": True, "eiou": True}
    assert v3_patch.validate_features({"aspp": True, "eiou": False}) == {
        "aspp": True,
        "eiou": False,
    }
    with pytest.raises(ValueError):
        v3_patch.validate_features({"aspp": True})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        v3_patch.validate_features({"aspp": 1, "eiou": False})  # type: ignore[dict-item]

    assert v3_patch.validate_aspp_dilations([3, 6, 12]) == (3, 6, 12)
    with pytest.raises(ValueError):
        v3_patch.validate_aspp_dilations([3, 6])
    with pytest.raises(ValueError):
        v3_patch.validate_aspp_dilations([3, 0, 12])


@pytest.mark.parametrize("dilations", [(3, 6, 12), (6, 12, 18)])
def test_v3_aspp_neck_shape_budget_and_step0_identity(
    dilations: tuple[int, int, int],
) -> None:
    neck = v3_patch.build_neck(
        channels=256,
        features={"aspp": True, "eiou": False},
        aspp_dilations=dilations,
        aspp_mid_channels=64,
    )
    param_count = sum(p.numel() for p in neck.parameters())
    assert 400_000 < param_count < 650_000

    x = torch.randn(2, 256, 40, 40, requires_grad=True)
    out = neck([x])
    assert len(out) == 1
    assert out[0].shape == x.shape
    assert torch.equal(out[0], x)

    loss = out[0].square().sum()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert neck.aspp.out_proj.weight.grad is not None
    assert float(neck.aspp.out_proj.weight.grad.abs().sum()) > 0.0


def test_compute_eiou_loss_properties_and_gradients() -> None:
    gt = torch.tensor([[0.5, 0.5, 0.2, 0.4], [0.3, 0.4, 0.1, 0.1]], dtype=torch.float32)
    pred_exact = gt.clone().detach().requires_grad_(True)
    loss_exact = v3_patch.compute_eiou_loss(pred_exact, gt)
    assert loss_exact.shape == (2,)
    assert torch.allclose(loss_exact, torch.zeros(2), atol=1e-6)

    pred_shifted = torch.tensor(
        [[0.55, 0.52, 0.25, 0.35], [0.32, 0.41, 0.12, 0.14]],
        dtype=torch.float32,
        requires_grad=True,
    )
    loss_shifted = v3_patch.compute_eiou_loss(pred_shifted, gt)
    assert (loss_shifted > 0).all()
    loss_shifted.sum().backward()
    assert pred_shifted.grad is not None and torch.isfinite(pred_shifted.grad).all()

    empty = torch.zeros((0, 4), dtype=torch.float32, requires_grad=True)
    assert float(v3_patch.compute_eiou_loss(empty, empty).item()) == 0.0


def test_v3_yaml_configs_and_eval_profiles_match() -> None:
    expected_names = (
        "aspp_d6_12_18",
        "aspp_d3_6_12",
        "eiou_only",
        "aspp_d3_6_12_eiou",
        "aspp_d6_12_18_eiou",
    )
    for name in expected_names:
        yaml_path = ROOT / "configs" / "v3" / f"{name}.yaml"
        json_path = ROOT / "evaluation" / "profiles" / "v3" / f"{name}.json"
        assert yaml_path.is_file(), f"Missing {yaml_path}"
        assert json_path.is_file(), f"Missing {json_path}"

        y = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        j = json.loads(json_path.read_text(encoding="utf-8"))

        assert y["training"]["epochs"] == 80
        assert y["training"]["patience"] == 10
        assert y["training"]["imgsz"] == 640
        assert y["training"]["resume"] is False
        assert y["rfo"]["enabled"] is False

        v3_eval = j["models"]["RFDETR_Medium"]["v3_improvements"]
        assert v3_eval["aspp"] is y["improvements"]["aspp"]
        assert v3_eval["eiou"] is y["improvements"]["eiou"]
        assert v3_eval["aspp_dilations"] == y["improvements"]["aspp_dilations"]
        assert j["benchmark_settings"]["protocol_name"] == "common-coco-v7-640-b1"
        assert j["models"]["RFDETR_Medium"]["weights"] == f"{y['outputs']['checkpoint_dir']}/best.pth"
        expected_model_keys = {
            "YOLOv26X",
            "FasterRCNN_ResNet50",
            "FasterRCNN_MobileNetv3Large",
            "FCOS_ResNet50_FPN",
            "YOLOv11",
            "RetinaNet",
            "RFDETR_Medium",
            "RTDETR_L",
        }
        assert set(j["models"]) == expected_model_keys
        for model_key, model_cfg in j["models"].items():
            assert model_cfg["enabled"] is (model_key == "RFDETR_Medium")


def test_v3_config_enforces_protocol_and_strict_booleans(tmp_path: Path) -> None:
    from training.train_improve_v3 import _load_and_validate_v3_config

    bad_protocol = tmp_path / "bad_proto.yaml"
    bad_protocol.write_text(
        yaml.safe_dump(
            {
                "training": {"epochs": 60, "patience": 10, "imgsz": 640},
                "improvements": {"aspp": True, "eiou": False, "aspp_dilations": [3, 6, 12]},
                "rfo": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="imgsz=640, patience=10, epochs=80, batch_size=16"):
        _load_and_validate_v3_config(bad_protocol)

    bad_batch = tmp_path / "bad_batch.yaml"
    bad_batch.write_text(
        yaml.safe_dump(
            {
                "training": {"epochs": 80, "patience": 10, "imgsz": 640, "batch_size": 8},
                "improvements": {"aspp": True, "eiou": False, "aspp_dilations": [3, 6, 12]},
                "rfo": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="batch_size=16"):
        _load_and_validate_v3_config(bad_batch)

    bad_bool = tmp_path / "bad_bool.yaml"
    bad_bool.write_text(
        yaml.safe_dump(
            {
                "training": {"epochs": 80, "patience": 10, "imgsz": 640},
                "improvements": {"aspp": "false", "eiou": True, "aspp_dilations": [3, 6, 12]},
                "rfo": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="explicitly true or false"):
        _load_and_validate_v3_config(bad_bool)


def test_probe_mode_uses_one_epoch_and_isolated_dirs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace
    from training import train_improve_v3

    cfg_path = tmp_path / "probe_valid.yaml"
    ckpt_base = tmp_path / "checkpoints" / "rfdetr_v3_probe_test"
    log_base = tmp_path / "logs" / "rfdetr_v3_probe_test"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "model": {"variant": "RFDETRMedium", "pretrained": True, "num_queries": 300},
                "training": {
                    "epochs": 80,
                    "patience": 10,
                    "imgsz": 640,
                    "batch_size": 16,
                    "seed": 42,
                    "resume": True,
                },
                "improvements": {
                    "aspp": True,
                    "eiou": True,
                    "aspp_dilations": [3, 6, 12],
                    "aspp_mid_channels": 64,
                },
                "outputs": {"checkpoint_dir": str(ckpt_base), "log_dir": str(log_base)},
                "rfo": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )

    recorded: dict[str, object] = {}

    class FakeModel:
        def train(self, **kwargs: object) -> None:
            recorded["train_kwargs"] = kwargs

    class FakeModelClass:
        @staticmethod
        def from_checkpoint(path: str, resolution: int = 640) -> object:
            recorded["reloaded_path"] = path
            recorded["reloaded_resolution"] = resolution
            return SimpleNamespace(model=SimpleNamespace(model="core_obj"))

    monkeypatch.setattr(train_improve_v3, "_validate_dataset", lambda p: str(p))
    monkeypatch.setattr(train_improve_v3, "_validate_coco_class_mapping", lambda p: None)
    monkeypatch.setattr(train_improve_v3.v3_patch, "install", lambda **kw: None)
    monkeypatch.setattr(train_improve_v3.v3_patch, "uninstall", lambda: None)
    monkeypatch.setattr(
        train_improve_v3.v3_patch,
        "verify_checkpoint_loaded",
        lambda core, path: recorded.update({"verified": (core, path)}),
    )
    monkeypatch.setattr(train_improve_v3, "_model_class", lambda variant: FakeModelClass)
    monkeypatch.setattr(train_improve_v3, "_make_model", lambda *a, **kw: FakeModel())
    monkeypatch.setattr(
        train_improve_v3,
        "_sync_checkpoint",
        lambda ckpt_dir: (ckpt_dir / "best.pth").write_bytes(b"ok"),
    )
    monkeypatch.setattr(train_improve_v3, "_export_tensorboard_logs", lambda *a: None)

    best_path = train_improve_v3.train_rfdetr(
        dataset_dir=str(tmp_path / "ds"),
        config_path=cfg_path,
        probe=True,
    )

    train_kwargs = recorded["train_kwargs"]
    assert isinstance(train_kwargs, dict)
    assert train_kwargs["epochs"] == 1
    assert train_kwargs.get("resume") is None
    assert str(train_kwargs["output_dir"]).endswith("_probe")
    assert best_path.endswith(str(Path(f"{ckpt_base}_probe") / "best.pth"))
    assert recorded["reloaded_path"] == best_path
    assert recorded["reloaded_resolution"] == 640
    assert recorded["verified"] == ("core_obj", best_path)

    bad_probe_cfg = tmp_path / "bad_epochs_1.yaml"
    bad_probe_cfg.write_text(
        yaml.safe_dump(
            {
                "training": {"epochs": 1, "patience": 10, "imgsz": 640, "batch_size": 16},
                "improvements": {"aspp": True, "eiou": True, "aspp_dilations": [3, 6, 12]},
                "rfo": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="epochs=80"):
        train_improve_v3.train_rfdetr(
            dataset_dir=str(tmp_path / "ds"),
            config_path=bad_probe_cfg,
            probe=True,
        )


def test_modal_auto_eval_profile_resolution() -> None:
    from training.train_improve_v3 import _resolve_v3_eval_config

    for yaml_path in sorted((ROOT / "configs" / "v3").glob("*.yaml")):
        stem = yaml_path.stem
        ckpt = f"/vol/checkpoints/rfdetr_v3_{stem}_s123/best.pth"
        cfg = _resolve_v3_eval_config(
            config_path=f"/workspace/configs/v3/{stem}.yaml",
            best_checkpoint=ckpt,
            dataset_dir="/vol/datasets/completed-project-5/coco",
            seed=123,
        )
        assert cfg["models"]["RFDETR_Medium"]["weights"] == ckpt
        assert (
            cfg["modal_settings"]["cloud_dataset_dir"]
            == "/vol/datasets/completed-project-5/coco"
        )
        assert (
            cfg["modal_settings"]["cloud_output_dir"]
            == f"/vol/runs/Common_COCO_Evaluation_Results/v3_{stem}_s123"
        )
