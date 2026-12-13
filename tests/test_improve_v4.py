"""Focused unit tests for RF-DETR-M v4 (FDR/FGL + DGQP/QAR + EMA Soup)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

from training import rfdetr_v4_patch as v4_patch

ROOT = Path(__file__).resolve().parents[1]


def test_validate_features_and_beta() -> None:
    assert v4_patch.validate_features(None) == {"fdr": True, "dgqp_qar": True}
    assert v4_patch.validate_features({"fdr": False, "dgqp_qar": False}) == {
        "fdr": False,
        "dgqp_qar": False,
    }
    with pytest.raises(ValueError):
        v4_patch.validate_features({"fdr": True})  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        v4_patch.validate_features({"fdr": 1, "dgqp_qar": False})  # type: ignore[dict-item]

    v4_patch.set_qar_beta(0.25)
    with pytest.raises(ValueError):
        v4_patch.set_qar_beta(1.5)
    v4_patch.set_qar_beta(0.0)


def test_fdr_head_step0_identity_and_gradients() -> None:
    head = v4_patch.build_fdr_head(hidden_dim=256, num_bins=16, max_delta=0.25)
    hs = torch.randn(2, 10, 256, requires_grad=True)
    boxes = torch.tensor(
        [[[0.5, 0.5, 0.3, 0.4]] * 10, [[0.05, 0.96, 0.22, 0.20]] * 10],
        dtype=torch.float32,
    )
    refined, logits, probs = head(hs, boxes)
    assert refined.shape == boxes.shape
    assert logits.shape == (2, 10, 4, 16)
    assert probs.shape == (2, 10, 4, 16)
    assert torch.allclose(refined, boxes, atol=1e-6)

    target = boxes + torch.tensor([0.02, -0.01, 0.03, -0.02])
    fgl = v4_patch.compute_fgl_loss(
        logits.reshape(-1, 4, 16),
        boxes.reshape(-1, 4),
        target.reshape(-1, 4),
        refined.reshape(-1, 4),
    )
    assert fgl.shape == (20,)
    assert torch.isfinite(fgl).all()
    fgl.mean().backward()
    for name, p in head.named_parameters():
        assert p.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
    assert float(head.out_proj.weight.grad.abs().sum()) > 0.0


def test_dgqp_head_and_qar_fusion() -> None:
    dgqp = v4_patch.build_dgqp_head(hidden_dim=256, use_fdr_stats=True, top_k=4)
    hs = torch.randn(2, 8, 256, requires_grad=True)
    edge_probs = torch.softmax(torch.randn(2, 8, 4, 16), dim=-1)
    q_logits = dgqp(hs, edge_probs)
    assert q_logits.shape == (2, 8, 1)

    boxes = torch.tensor([[[0.5, 0.5, 0.3, 0.3]] * 8] * 2, dtype=torch.float32)
    q_loss = v4_patch.compute_quality_loss(
        q_logits.reshape(-1, 1), boxes.reshape(-1, 4), boxes.reshape(-1, 4)
    )
    assert q_loss.shape == (16,)
    assert torch.isfinite(q_loss).all()
    q_loss.mean().backward()
    for name, p in dgqp.named_parameters():
        assert p.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p.grad).all()

    pred_logits = torch.randn(2, 8, 32)
    fused_zero = v4_patch.fuse_qar_logits(pred_logits, q_logits.detach(), beta=0.0)
    assert torch.equal(fused_zero, pred_logits)
    fused_pos = v4_patch.fuse_qar_logits(pred_logits, q_logits.detach(), beta=0.30)
    assert not torch.allclose(fused_pos, pred_logits)

    empty_fgl = v4_patch.compute_fgl_loss(
        torch.zeros((0, 4, 16)),
        torch.zeros((0, 4)),
        torch.zeros((0, 4)),
        torch.zeros((0, 4)),
    )
    empty_q = v4_patch.compute_quality_loss(
        torch.zeros((0, 1)), torch.zeros((0, 4)), torch.zeros((0, 4))
    )
    assert float(empty_fgl.item()) == 0.0
    assert float(empty_q.item()) == 0.0


def test_v4_yaml_configs_and_eval_profiles_match() -> None:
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
    for name in ("full", "fdr_only", "native_soup"):
        y = yaml.safe_load((ROOT / "configs" / "v4" / f"{name}.yaml").read_text(encoding="utf-8"))
        assert y["training"]["epochs"] == 80
        assert y["training"]["patience"] == 10
        assert y["training"]["imgsz"] == 640
        assert y["training"]["batch_size"] == 16
        assert y["training"]["resume"] is False
        assert y["rfo"]["enabled"] is False

    for profile_name in ("full_single", "full_soup", "fdr_only", "native_soup"):
        j = json.loads(
            (ROOT / "evaluation" / "profiles" / "v4" / f"{profile_name}.json").read_text(
                encoding="utf-8"
            )
        )
        assert j["benchmark_settings"]["protocol_name"] == "common-coco-v7-640-b1"
        assert set(j["models"]) == expected_model_keys
        for mk, mc in j["models"].items():
            assert mc["enabled"] is (mk == "RFDETR_Medium")


def test_v4_probe_and_eval_config_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training import train_improve_v4

    cfg = train_improve_v4._resolve_v4_eval_config(
        config_path="/workspace/configs/v4/full.yaml",
        best_checkpoint="/vol/checkpoints/rfdetr_v4_full_s7/best_soup.pth",
        dataset_dir="/vol/datasets/completed-project-5/coco",
        seed=7,
    )
    assert cfg["models"]["RFDETR_Medium"]["weights"] == "/vol/checkpoints/rfdetr_v4_full_s7/best_soup.pth"
    assert cfg["modal_settings"]["cloud_output_dir"] == "/vol/runs/Common_COCO_Evaluation_Results/v4_full_soup_s7"

    cfg_path = tmp_path / "v4_probe.yaml"
    ckpt_base = tmp_path / "checkpoints" / "rfdetr_v4_test"
    log_base = tmp_path / "logs" / "rfdetr_v4_test"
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
                "improvements": {"fdr": True, "dgqp_qar": True, "ema_soup": True},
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
            return SimpleNamespace(model=SimpleNamespace(model="core_obj"))

    monkeypatch.setattr(train_improve_v4, "_validate_dataset", lambda p: str(p))
    monkeypatch.setattr(train_improve_v4, "_validate_coco_class_mapping", lambda p: None)
    monkeypatch.setattr(train_improve_v4.v4_patch, "install", lambda **kw: None)
    monkeypatch.setattr(train_improve_v4.v4_patch, "uninstall", lambda: None)
    monkeypatch.setattr(
        train_improve_v4.v4_patch,
        "verify_checkpoint_loaded",
        lambda core, path: recorded.update({"verified": (core, path)}),
    )
    monkeypatch.setattr(train_improve_v4, "_model_class", lambda variant: FakeModelClass)
    monkeypatch.setattr(train_improve_v4, "_make_model", lambda *a, **kw: FakeModel())
    monkeypatch.setattr(
        train_improve_v4,
        "_sync_checkpoint",
        lambda ckpt_dir: (ckpt_dir / "best.pth").write_bytes(b"ok"),
    )
    monkeypatch.setattr(train_improve_v4, "_export_tensorboard_logs", lambda *a: None)

    best_path = train_improve_v4.train_rfdetr(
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
    assert recorded["verified"] == ("core_obj", best_path)


def test_ema_snapshot_parsing_and_greedy_soup_anchor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training import train_improve_v4

    snap_dir = tmp_path / "ema_snapshots"
    snap_dir.mkdir()

    def _save_ckpt(path: Path, w_val: float, tag: int) -> None:
        torch.save(
            {
                "model": {
                    "weight": torch.tensor([w_val], dtype=torch.float32),
                    "step": torch.tensor([tag], dtype=torch.int64),
                }
            },
            path,
        )

    best_path = tmp_path / "best.pth"
    _save_ckpt(best_path, 1.0, 10)
    dup_snap = snap_dir / "ema_ep010_val0.875000.pth"
    good_snap = snap_dir / "ema_ep012_val0.874000.pth"
    bad_snap = snap_dir / "ema_ep015_val0.870000.pth"
    _save_ckpt(dup_snap, 1.0, 10)
    _save_ckpt(good_snap, 3.0, 12)
    _save_ckpt(bad_snap, 9.0, 15)
    (snap_dir / "unrelated.txt").write_text("ignore", encoding="utf-8")

    loaded = train_improve_v4._load_existing_ema_snapshots(snap_dir)
    assert [ep for _, ep, _ in loaded] == [10, 12, 15]
    assert loaded[0][0] == pytest.approx(0.875)

    class FakeModelClass:
        @staticmethod
        def from_checkpoint(path: str, resolution: int = 640) -> object:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
            return SimpleNamespace(w=float(ckpt["model"]["weight"].item()))

    def fake_val_eval(wrapper: object, _val_dir: Path) -> float:
        # Peak at w == 2.0 (average of best=1.0 and good=3.0)
        return 0.880 - 0.01 * abs(wrapper.w - 2.0)  # type: ignore[attr-defined]

    monkeypatch.setattr(train_improve_v4, "_evaluate_val_coco_map", fake_val_eval)

    out_soup = tmp_path / "best_soup.pth"
    soup_path, best_val = train_improve_v4._build_val_greedy_soup(
        FakeModelClass,
        640,
        loaded,
        tmp_path,
        out_soup,
        anchor_checkpoint=best_path,
    )
    assert soup_path == out_soup
    assert best_val == pytest.approx(0.880)
    final = torch.load(out_soup, map_location="cpu", weights_only=False)
    assert final["v4_soup_epochs"] == ["best", 12]
    assert float(final["model"]["weight"].item()) == pytest.approx(2.0)
    assert int(final["model"]["step"].item()) == 10


def test_extract_state_dict_and_build_soup_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from training import train_improve_v4

    base_state = {
        "backbone.weight": torch.tensor([1.0], dtype=torch.float32),
        "step": torch.tensor([5], dtype=torch.int64),
    }

    # 1. Direct .pth dict
    direct = train_improve_v4._extract_state_dict_matching({"model": base_state}, base_state)
    assert direct is not None and direct[1] == "model"

    # 2. Lightning .ckpt state_dict with model. prefix
    ckpt_sd = {"state_dict": {f"model.{k}": v for k, v in base_state.items()}}
    from_sd = train_improve_v4._extract_state_dict_matching(ckpt_sd, base_state)
    assert from_sd is not None and from_sd[1] == "state_dict:model"

    # 3. Callback EMA dict
    cb_ckpt = {
        "callbacks": {
            "EMACallback": {"ema_state_dict": dict(base_state)}
        }
    }
    from_cb = train_improve_v4._extract_state_dict_matching(cb_ckpt, base_state)
    assert from_cb is not None and "EMACallback" in from_cb[1]

    # 4. Shape mismatch -> None
    bad_ckpt = {"model": {"backbone.weight": torch.tensor([1.0, 2.0]), "step": base_state["step"]}}
    assert train_improve_v4._extract_state_dict_matching(bad_ckpt, base_state) is None

    # 5. End-to-end build_soup_only_v4
    ckpt_dir = tmp_path / "rfdetr_v4_native_soup"
    ckpt_dir.mkdir()
    torch.save({"model": base_state, "args": {"seed": 42}}, ckpt_dir / "best.pth")
    torch.save(
        {
            "model": {
                "backbone.weight": torch.tensor([3.0], dtype=torch.float32),
                "step": torch.tensor([19], dtype=torch.int64),
            }
        },
        ckpt_dir / "last_ema.pth",
    )
    torch.save(
        {
            "state_dict": {
                "model.backbone.weight": torch.tensor([9.0], dtype=torch.float32),
                "model.step": torch.tensor([14], dtype=torch.int64),
            }
        },
        ckpt_dir / "checkpoint_14.ckpt",
    )

    cfg_path = tmp_path / "native_soup.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "model": {"variant": "RFDETRMedium"},
                "training": {"epochs": 80, "patience": 10, "imgsz": 640, "batch_size": 16, "seed": 42},
                "improvements": {"fdr": False, "dgqp_qar": False, "ema_soup": True, "soup_top_k": 5},
                "outputs": {"checkpoint_dir": str(ckpt_dir)},
                "rfo": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )

    class FakeModelClass:
        @staticmethod
        def from_checkpoint(path: str, resolution: int = 640) -> object:
            c = torch.load(path, map_location="cpu", weights_only=False)
            return SimpleNamespace(w=float(c["model"]["backbone.weight"].item()))

    monkeypatch.setattr(train_improve_v4, "_validate_dataset", lambda p: str(p))
    monkeypatch.setattr(train_improve_v4, "_validate_coco_class_mapping", lambda p: None)
    monkeypatch.setattr(train_improve_v4.v4_patch, "install", lambda **kw: None)
    monkeypatch.setattr(train_improve_v4.v4_patch, "uninstall", lambda: None)
    monkeypatch.setattr(train_improve_v4, "_model_class", lambda v: FakeModelClass)
    monkeypatch.setattr(
        train_improve_v4,
        "_evaluate_val_coco_map",
        lambda w, _d: 0.885 - 0.01 * abs(w.w - 2.0),  # peak at average(1.0, 3.0) = 2.0
    )

    committed = {"count": 0}
    out = train_improve_v4.build_soup_only_v4(
        dataset_dir=str(tmp_path / "ds"),
        config_path=cfg_path,
        commit_fn=lambda: committed.__setitem__("count", committed["count"] + 1),
    )
    assert out == str(ckpt_dir / "best_soup.pth")
    assert committed["count"] == 1
    soup_ckpt = torch.load(out, map_location="cpu", weights_only=False)
    assert float(soup_ckpt["model"]["backbone.weight"].item()) == pytest.approx(2.0)
    assert soup_ckpt["v4_soup_epochs"] == ["best.pth", "last_ema.pth[model]"]
    assert (ckpt_dir / "v4_val_summary.json").is_file()
