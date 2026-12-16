"""Focused unit tests for RF-DETR-M v5 (Wise-IoU v3 Matcher+Loss + EMA Soup)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import yaml

from training import rfdetr_v5_wiou_patch as v5_patch

ROOT = Path(__file__).resolve().parents[1]


def test_validate_features() -> None:
    assert v5_patch.validate_features(None) == {
        "wiou_loss": True,
        "wiou_matcher": True,
    }
    assert v5_patch.validate_features({"wiou_loss": True, "wiou_matcher": False}) == {
        "wiou_loss": True,
        "wiou_matcher": False,
    }
    with pytest.raises(ValueError):
        v5_patch.validate_features({"wiou_loss": True})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        v5_patch.validate_features({"wiou_loss": 1, "wiou_matcher": True})  # type: ignore[dict-item]


def test_compute_wiou_v3_loss_properties_and_gradients() -> None:
    target = torch.tensor([[0.5, 0.5, 0.3, 0.4], [0.25, 0.3, 0.2, 0.2]])
    identical = target.clone().requires_grad_(True)
    loss_id, mean_id = v5_patch.compute_wiou_v3_loss(identical, target, iou_mean=0.5)
    assert float(loss_id.abs().max().item()) < 1e-6
    assert mean_id == pytest.approx(0.0, abs=1e-6)

    # Medium-quality box (slight offset) vs extreme outlier box (far away)
    pred = torch.tensor(
        [[0.52, 0.51, 0.31, 0.39], [0.90, 0.90, 0.10, 0.10]],
        requires_grad=True,
    )
    loss_vec, batch_mean = v5_patch.compute_wiou_v3_loss(pred, target, iou_mean=0.35)
    assert loss_vec.shape == (2,)
    assert torch.isfinite(loss_vec).all()
    assert 0.0 < batch_mean <= 1.0
    loss_vec.sum().backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
    assert float(pred.grad.abs().sum()) > 0.0

    # Empty boxes safety
    empty = torch.zeros((0, 4), dtype=torch.float32, requires_grad=True)
    empty_loss, empty_mean = v5_patch.compute_wiou_v3_loss(empty, empty, iou_mean=0.42)
    assert float(empty_loss.item()) == 0.0
    assert empty_mean == pytest.approx(0.42)


def test_pairwise_wiou_v1_similarity() -> None:
    b1 = torch.tensor([[0.1, 0.1, 0.4, 0.4], [0.5, 0.5, 0.8, 0.8]])
    b2 = torch.tensor([[0.1, 0.1, 0.4, 0.4], [0.6, 0.6, 0.9, 0.9]])
    sim = v5_patch.pairwise_wiou_v1_similarity(b1, b2)
    assert sim.shape == (2, 2)
    assert float(sim[0, 0].item()) == pytest.approx(1.0, abs=1e-6)
    assert float(sim[0, 0].item()) > float(sim[0, 1].item())


def test_v5_yaml_configs_and_eval_profiles_match() -> None:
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
    for name in ("wiou_matcher_soup", "wiou_loss_only"):
        y = yaml.safe_load((ROOT / "configs" / "v5" / f"{name}.yaml").read_text(encoding="utf-8"))
        assert y["training"]["epochs"] == 80
        assert y["training"]["patience"] == 10
        assert y["training"]["imgsz"] == 640
        assert y["training"]["batch_size"] == 16
        assert y["training"]["resume"] is False
        assert y["rfo"]["enabled"] is False

    for profile_name in ("wiou_single", "wiou_soup"):
        j = json.loads(
            (ROOT / "evaluation" / "profiles" / "v5" / f"{profile_name}.json").read_text(
                encoding="utf-8"
            )
        )
        assert j["benchmark_settings"]["protocol_name"] == "common-coco-v7-640-b1"
        assert set(j["models"]) == expected_model_keys
        for mk, mc in j["models"].items():
            assert mc["enabled"] is (mk == "RFDETR_Medium")
        assert "v4_improvements" not in j["models"]["RFDETR_Medium"]
        assert "v3_improvements" not in j["models"]["RFDETR_Medium"]
