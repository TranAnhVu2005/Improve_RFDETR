"""Modal entrypoint for baseline or improved RF-DETR training."""

import importlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import modal


APP_NAME = "rfdetr-baseline"
VOLUME_NAME = os.environ.get("RFDETR_VOLUME_NAME", "rfdetr-storage")
ROBOFLOW_SECRET_NAME = os.environ.get(
    "ROBOFLOW_SECRET_NAME", "roboflow-api-key")
REMOTE_ROOT = "/workspace"
VOLUME_ROOT = "/vol"
DEFAULT_DATASET_DIR = f"{VOLUME_ROOT}/datasets/completed-project-5/coco"
ROBOFLOW_WORKSPACE = "nckhcict2025"
ROBOFLOW_PROJECT = "completed-project"
ROBOFLOW_VERSION = 5

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
roboflow_secret = modal.Secret.from_name(ROBOFLOW_SECRET_NAME)


def _build_dataset_image() -> modal.Image:
    return modal.Image.debian_slim(python_version="3.11").pip_install("roboflow")


def _build_image(
    rfdetr_requirement: str,
    extra_requirements: tuple[str, ...] = (),
) -> modal.Image:
    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            rfdetr_requirement,
            "PyYAML",
            "pandas",
            "tensorboard",
            *extra_requirements,
        )
        .workdir(REMOTE_ROOT)
    )
    return image.add_local_dir(
        str(Path(__file__).resolve().parents[1]),
        remote_path=REMOTE_ROOT,
        ignore=[
            ".git",
            ".venv",
            ".env",
            ".env.*",
            "**/.env",
            "**/.env.*",
            "datasets/**",
            "checkpoints/**",
            "logs/**",
            "outputs/**",
            "**/__pycache__",
            "**/*.pth",
            "**/events.out.tfevents.*",
            "docs/**",
            "papers/**",
            "experiments/**",
            "artifacts/**",
        ],
    )


image = _build_image("rfdetr[train,loggers]")
improved_image = _build_image("rfdetr[train,loggers]==1.11.2")
improve_v2_image = _build_image(
    "rfdetr[train,loggers]==1.11.2",
    extra_requirements=("opencv-python-headless",),
)
dataset_image = _build_dataset_image()


def _is_valid_coco_dataset(path: Path) -> bool:
    return all(
        (path / split / "_annotations.coco.json").is_file()
        for split in ("train", "valid")
    )


def _find_coco_dataset(root: Path) -> Path | None:
    if _is_valid_coco_dataset(root):
        return root
    for candidate in root.rglob("*"):
        if candidate.is_dir() and _is_valid_coco_dataset(candidate):
            return candidate
    return None


@app.function(
    image=dataset_image,
    timeout=60 * 60,
    volumes={VOLUME_ROOT: volume},
    secrets=[roboflow_secret],
)
def ensure_roboflow_dataset(dataset_dir: str = DEFAULT_DATASET_DIR) -> str:
    destination = Path(dataset_dir)
    if _is_valid_coco_dataset(destination):
        print(f"Using existing Roboflow COCO dataset: {destination}")
        return str(destination)

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise RuntimeError(
            f"Modal Secret '{ROBOFLOW_SECRET_NAME}' must contain ROBOFLOW_API_KEY."
        )

    Roboflow = importlib.import_module("roboflow").Roboflow

    print(
        f"Dataset not found at {destination}; downloading "
        f"{ROBOFLOW_WORKSPACE}/{ROBOFLOW_PROJECT}/{ROBOFLOW_VERSION} in COCO format."
    )
    with tempfile.TemporaryDirectory(prefix="roboflow-coco-") as temp_dir:
        # Roboflow skips downloading when the requested location already exists.
        # Use a new child path because TemporaryDirectory itself already exists.
        download_location = Path(temp_dir) / "dataset"
        downloaded = (
            Roboflow(api_key=api_key)
            .workspace(ROBOFLOW_WORKSPACE)
            .project(ROBOFLOW_PROJECT)
            .version(ROBOFLOW_VERSION)
            .download("coco", location=str(download_location))
        )
        download_root = Path(
            getattr(downloaded, "location", download_location))
        source = _find_coco_dataset(download_root)
        if source is None:
            raise FileNotFoundError(
                "Roboflow download completed, but train/valid COCO annotations "
                f"were not found under {download_root}."
            )

        destination.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, destination, dirs_exist_ok=True)

    if not _is_valid_coco_dataset(destination):
        raise FileNotFoundError(
            "Downloaded dataset is missing train/valid COCO annotations "
            f"under {destination}."
        )

    volume.commit()
    print(f"Dataset saved to Modal Volume: {destination}")
    return str(destination)


@app.function(
    image=improved_image,
    gpu="A100",
    timeout=24 * 60 * 60,
    volumes={VOLUME_ROOT: volume},
)
def train_baseline(
    dataset_dir: str = "/vol/datasets/completed-project-5/coco",
    config_path: str = "/workspace/configs/baseline.yaml",
    seed: int | None = None,
) -> str:
    from training.train_baseline import train_rfdetr

    return train_rfdetr(
        dataset_dir=dataset_dir,
        config_path=config_path,
        commit_fn=volume.commit,
        seed=seed,
    )


@app.function(
    image=improved_image,
    gpu="A100",
    timeout=24 * 60 * 60,
    volumes={VOLUME_ROOT: volume},
)
def train_improved(
    dataset_dir: str = "/vol/datasets/completed-project-5/coco",
    config_path: str = "/workspace/configs/v1/all6.yaml",
) -> str:
    from training.train_improve_v1 import train_rfdetr

    return train_rfdetr(
        dataset_dir=dataset_dir,
        config_path=config_path,
        commit_fn=volume.commit,
    )


@app.function(
    image=improve_v2_image,
    gpu="A100",
    timeout=24 * 60 * 60,
    volumes={VOLUME_ROOT: volume},
)
def train_improved_v2(
    dataset_dir: str = "/vol/datasets/completed-project-5/coco",
    config_path: str = "/workspace/configs/v2/all5.yaml",
) -> str:
    from training.train_improve_v2 import train_rfdetr

    return train_rfdetr(
        dataset_dir=dataset_dir,
        config_path=config_path,
        commit_fn=volume.commit,
    )


def _resolve_v3_eval_config(
    config_path: str,
    best_checkpoint: str,
    dataset_dir: str,
    eval_profile: str | None = None,
    seed: int | None = None,
) -> dict:
    from training.train_improve_v3 import _resolve_v3_eval_config as _resolve

    return _resolve(
        config_path=config_path,
        best_checkpoint=best_checkpoint,
        dataset_dir=dataset_dir,
        eval_profile=eval_profile,
        seed=seed,
        remote_root=REMOTE_ROOT,
    )


@app.function(
    image=improved_image,
    gpu="A100",
    timeout=24 * 60 * 60,
    volumes={VOLUME_ROOT: volume},
)
def train_improved_v3(
    dataset_dir: str = "/vol/datasets/completed-project-5/coco",
    config_path: str = "/workspace/configs/v3/aspp_d3_6_12_eiou.yaml",
    seed: int | None = None,
    probe: bool = False,
    auto_eval: bool = False,
    eval_profile: str | None = None,
) -> str:
    from training.train_improve_v3 import train_rfdetr

    best_checkpoint = train_rfdetr(
        dataset_dir=dataset_dir,
        config_path=config_path,
        commit_fn=volume.commit,
        seed=seed,
        probe=probe,
    )
    if auto_eval:
        eval_cfg = _resolve_v3_eval_config(
            config_path=config_path,
            best_checkpoint=best_checkpoint,
            dataset_dir=dataset_dir,
            eval_profile=eval_profile,
            seed=seed,
        )
        print(
            "[AUTO-EVAL] Triggering deployed evaluator "
            "'app-common-coco-evaluate/evaluate_models_cloud'...",
            flush=True,
        )
        eval_fn = modal.Function.from_name(
            "app-common-coco-evaluate", "evaluate_models_cloud"
        )
        files_data = eval_fn.remote(
            model_names=["RFDETR_Medium"], config_dict=eval_cfg
        )
        out_dir = eval_cfg["modal_settings"]["cloud_output_dir"]
        if isinstance(files_data, dict) and "result_RFDETR_Medium.json" in files_data:
            res = json.loads(
                files_data["result_RFDETR_Medium.json"].decode("utf-8")
            )
            print(
                "[AUTO-EVAL] Test Results "
                f"(mAP@50-95={res.get('mAP50_95')}, "
                f"mAP@50={res.get('mAP50')}, "
                f"mAP@75={res.get('mAP75')}, "
                f"AP_medium={res.get('AP_medium')}, "
                f"AP_large={res.get('AP_large')}, "
                f"P={res.get('Precision')}, "
                f"R={res.get('Recall')}, "
                f"F1={res.get('F1')}, "
                f"FPS={res.get('FPS')}) | "
                f"Volume output root: {out_dir}",
                flush=True,
            )
        else:
            print(
                f"[AUTO-EVAL] Finished; check Modal Volume under {out_dir}.",
                flush=True,
            )
    return best_checkpoint


@app.function(
    image=improved_image,
    gpu="A100",
    timeout=30 * 60,
)
def smoke_test_improved_v3(
    config_path: str = "/workspace/configs/v3/aspp_d3_6_12_eiou.yaml",
) -> None:
    from training.train_improve_v3 import smoke_test_v3

    smoke_test_v3(config_path=config_path)


def _resolve_v4_eval_config(
    config_path: str,
    best_checkpoint: str,
    dataset_dir: str,
    eval_profile: str | None = None,
    seed: int | None = None,
) -> dict:
    from training.train_improve_v4 import _resolve_v4_eval_config as _resolve

    return _resolve(
        config_path=config_path,
        best_checkpoint=best_checkpoint,
        dataset_dir=dataset_dir,
        eval_profile=eval_profile,
        seed=seed,
        remote_root=REMOTE_ROOT,
    )


@app.function(
    image=improved_image,
    gpu="A100",
    timeout=24 * 60 * 60,
    volumes={VOLUME_ROOT: volume},
)
def train_improved_v4(
    dataset_dir: str = "/vol/datasets/completed-project-5/coco",
    config_path: str = "/workspace/configs/v4/full.yaml",
    seed: int | None = None,
    probe: bool = False,
    auto_eval: bool = False,
    eval_profile: str | None = None,
) -> str:
    from training.train_improve_v4 import train_rfdetr

    best_checkpoint = train_rfdetr(
        dataset_dir=dataset_dir,
        config_path=config_path,
        commit_fn=volume.commit,
        seed=seed,
        probe=probe,
    )
    if auto_eval:
        eval_cfg = _resolve_v4_eval_config(
            config_path=config_path,
            best_checkpoint=best_checkpoint,
            dataset_dir=dataset_dir,
            eval_profile=eval_profile,
            seed=seed,
        )
        print(
            "[AUTO-EVAL] Triggering deployed evaluator "
            "'app-common-coco-evaluate/evaluate_models_cloud'...",
            flush=True,
        )
        eval_fn = modal.Function.from_name(
            "app-common-coco-evaluate", "evaluate_models_cloud"
        )
        files_data = eval_fn.remote(
            model_names=["RFDETR_Medium"], config_dict=eval_cfg
        )
        out_dir = eval_cfg["modal_settings"]["cloud_output_dir"]
        if isinstance(files_data, dict) and "result_RFDETR_Medium.json" in files_data:
            res = json.loads(
                files_data["result_RFDETR_Medium.json"].decode("utf-8")
            )
            print(
                "[AUTO-EVAL] Test Results "
                f"(mAP@50-95={res.get('mAP50_95')}, "
                f"mAP@50={res.get('mAP50')}, "
                f"mAP@75={res.get('mAP75')}, "
                f"AP_medium={res.get('AP_medium')}, "
                f"AP_large={res.get('AP_large')}, "
                f"P={res.get('Precision')}, "
                f"R={res.get('Recall')}, "
                f"F1={res.get('F1')}, "
                f"FPS={res.get('FPS')}) | "
                f"Volume output root: {out_dir}",
                flush=True,
            )
        else:
            print(
                f"[AUTO-EVAL] Finished; check Modal Volume under {out_dir}.",
                flush=True,
            )
    return best_checkpoint


@app.function(
    image=improved_image,
    gpu="A100",
    timeout=30 * 60,
)
def smoke_test_improved_v4(
    config_path: str = "/workspace/configs/v4/full.yaml",
) -> None:
    from training.train_improve_v4 import smoke_test_v4

    smoke_test_v4(config_path=config_path)


@app.function(
    image=improved_image,
    gpu="A100",
    timeout=60 * 60,
    volumes={VOLUME_ROOT: volume},
)
def soup_only_improved_v4(
    dataset_dir: str = "/vol/datasets/completed-project-5/coco",
    config_path: str = "/workspace/configs/v4/native_soup.yaml",
    seed: int | None = None,
) -> str:
    from training.train_improve_v4 import build_soup_only_v4

    return build_soup_only_v4(
        dataset_dir=dataset_dir,
        config_path=config_path,
        commit_fn=volume.commit,
        seed=seed,
    )


@app.function(
    image=improved_image,
    gpu="A100",
    timeout=24 * 60 * 60,
    volumes={VOLUME_ROOT: volume},
)
def train_improved_v5(
    dataset_dir: str = "/vol/datasets/completed-project-5/coco",
    config_path: str = "/workspace/configs/v5/wiou_matcher_soup.yaml",
    seed: int | None = None,
    probe: bool = False,
) -> str:
    from training.train_improve_v5 import train_rfdetr

    return train_rfdetr(
        dataset_dir=dataset_dir,
        config_path=config_path,
        commit_fn=volume.commit,
        seed=seed,
        probe=probe,
    )


@app.function(
    image=improved_image,
    gpu="A100",
    timeout=30 * 60,
)
def smoke_test_improved_v5(
    config_path: str = "/workspace/configs/v5/wiou_matcher_soup.yaml",
) -> None:
    from training.train_improve_v5 import smoke_test_v5

    smoke_test_v5(config_path=config_path)


@app.function(
    image=improved_image,
    gpu="A100",
    timeout=60 * 60,
    volumes={VOLUME_ROOT: volume},
)
def soup_only_improved_v5(
    dataset_dir: str = "/vol/datasets/completed-project-5/coco",
    config_path: str = "/workspace/configs/v5/wiou_matcher_soup.yaml",
    seed: int | None = None,
) -> str:
    from training.train_improve_v5 import build_soup_only_v5

    return build_soup_only_v5(
        dataset_dir=dataset_dir,
        config_path=config_path,
        commit_fn=volume.commit,
        seed=seed,
    )


@app.local_entrypoint()
def main(
    mode: str = "baseline",
    dataset_dir: str = DEFAULT_DATASET_DIR,
    config_path: str | None = None,
    seed: int | None = None,
    smoke_test_only: bool = False,
    probe: bool = False,
    auto_eval: bool = False,
    eval_profile: str | None = None,
    soup_only: bool = False,
) -> None:
    if mode not in ("baseline", "improve", "improve_v2", "improve_v3", "improve_v4", "improve_v5"):
        raise ValueError(
            "mode must be 'baseline', 'improve', 'improve_v2', 'improve_v3', 'improve_v4', or 'improve_v5'."
        )
    if soup_only and mode not in ("improve_v4", "improve_v5"):
        raise ValueError("--soup-only is currently supported for mode='improve_v4' or 'improve_v5'.")
    if soup_only and (probe or smoke_test_only):
        raise ValueError("--soup-only cannot be combined with --probe or --smoke-test-only.")
    if probe and smoke_test_only:
        raise ValueError("--probe and --smoke-test-only cannot be used together.")
    if probe and mode not in ("improve_v3", "improve_v4", "improve_v5"):
        raise ValueError("--probe is currently supported for mode='improve_v3', 'improve_v4', or 'improve_v5'.")
    if auto_eval and smoke_test_only:
        raise ValueError("--auto-eval cannot be used with --smoke-test-only.")
    if auto_eval and probe:
        raise ValueError(
            "--auto-eval cannot be used with --probe (do not evaluate the test set on a 1-epoch probe)."
        )
    if auto_eval and mode not in ("improve_v3", "improve_v4"):
        raise ValueError("--auto-eval is currently supported for mode='improve_v3' or 'improve_v4'.")
    if smoke_test_only:
        if mode == "improve_v3":
            smoke_test_improved_v3.remote(
                config_path=config_path or "/workspace/configs/v3/aspp_d3_6_12_eiou.yaml"
            )
        elif mode == "improve_v4":
            smoke_test_improved_v4.remote(
                config_path=config_path or "/workspace/configs/v4/full.yaml"
            )
        elif mode == "improve_v5":
            smoke_test_improved_v5.remote(
                config_path=config_path or "/workspace/configs/v5/wiou_matcher_soup.yaml"
            )
        else:
            raise ValueError(
                "--smoke-test-only is currently supported for mode='improve_v3', 'improve_v4', or 'improve_v5'."
            )
        return

    dataset_dir = ensure_roboflow_dataset.remote(dataset_dir)
    if mode == "baseline":
        function_call = train_baseline.spawn(
            dataset_dir=dataset_dir,
            config_path=config_path or "/workspace/configs/baseline.yaml",
            seed=seed,
        )
        print(
            "RF-DETR baseline (rfdetr==1.11.2) submitted as a background Modal FunctionCall. "
            f"FunctionCall ID: {function_call.object_id}. "
            "Monitor it in the Modal Dashboard."
        )
        return
    elif mode == "improve":
        # Submit as a durable background input. Do not wait on .get() here:
        # the user should be able to close the local terminal without tying the
        # training input's lifetime to this local entrypoint.
        function_call = train_improved.spawn(
            dataset_dir=dataset_dir,
            config_path=config_path or "/workspace/configs/v1/all6.yaml",
        )
        print(
            "Improved training submitted as a background Modal FunctionCall. "
            f"FunctionCall ID: {function_call.object_id}. "
            "Monitor it in the Modal Dashboard."
        )
        return
    elif mode == "improve_v2":
        function_call = train_improved_v2.spawn(
            dataset_dir=dataset_dir,
            config_path=config_path or "/workspace/configs/v2/all5.yaml",
        )
        print(
            "RF-DETR v2 training submitted as a background Modal FunctionCall. "
            f"FunctionCall ID: {function_call.object_id}. "
            "Monitor it in the Modal Dashboard."
        )
        return
    elif mode == "improve_v3":
        resolved_config = config_path or "/workspace/configs/v3/aspp_d3_6_12_eiou.yaml"
        if probe:
            checkpoint = train_improved_v3.remote(
                dataset_dir=dataset_dir,
                config_path=resolved_config,
                seed=seed,
                probe=True,
            )
            print(f"RF-DETR v3 1-epoch probe finished. Best checkpoint: {checkpoint}")
            return
        if auto_eval:
            _resolve_v3_eval_config(
                config_path=resolved_config,
                best_checkpoint="/vol/checkpoints/placeholder/best.pth",
                dataset_dir=dataset_dir,
                eval_profile=eval_profile,
                seed=seed,
            )
        function_call = train_improved_v3.spawn(
            dataset_dir=dataset_dir,
            config_path=resolved_config,
            seed=seed,
            auto_eval=auto_eval,
            eval_profile=eval_profile,
        )
        print(
            "RF-DETR v3 training submitted as a background Modal FunctionCall"
            f" (auto_eval={auto_eval}). "
            f"FunctionCall ID: {function_call.object_id}. "
            "Monitor it in the Modal Dashboard."
        )
        return
    elif mode == "improve_v4":
        resolved_config = config_path or "/workspace/configs/v4/full.yaml"
        if soup_only:
            function_call = soup_only_improved_v4.spawn(
                dataset_dir=dataset_dir,
                config_path=resolved_config,
                seed=seed,
            )
            print(
                "RF-DETR v4 soup-only submitted as a background Modal FunctionCall. "
                f"FunctionCall ID: {function_call.object_id}. "
                "Monitor it in the Modal Dashboard."
            )
            return
        if probe:
            checkpoint = train_improved_v4.remote(
                dataset_dir=dataset_dir,
                config_path=resolved_config,
                seed=seed,
                probe=True,
            )
            print(f"RF-DETR v4 1-epoch probe finished. Best checkpoint: {checkpoint}")
            return
        if auto_eval:
            _resolve_v4_eval_config(
                config_path=resolved_config,
                best_checkpoint="/vol/checkpoints/placeholder/best.pth",
                dataset_dir=dataset_dir,
                eval_profile=eval_profile,
                seed=seed,
            )
        function_call = train_improved_v4.spawn(
            dataset_dir=dataset_dir,
            config_path=resolved_config,
            seed=seed,
            auto_eval=auto_eval,
            eval_profile=eval_profile,
        )
        print(
            "RF-DETR v4 training submitted as a background Modal FunctionCall"
            f" (auto_eval={auto_eval}). "
            f"FunctionCall ID: {function_call.object_id}. "
            "Monitor it in the Modal Dashboard."
        )
        return
    elif mode == "improve_v5":
        resolved_config = config_path or "/workspace/configs/v5/wiou_matcher_soup.yaml"
        if soup_only:
            function_call = soup_only_improved_v5.spawn(
                dataset_dir=dataset_dir,
                config_path=resolved_config,
                seed=seed,
            )
            print(
                "RF-DETR v5 soup-only submitted as a background Modal FunctionCall. "
                f"FunctionCall ID: {function_call.object_id}. "
                "Monitor it in the Modal Dashboard."
            )
            return
        if probe:
            checkpoint = train_improved_v5.remote(
                dataset_dir=dataset_dir,
                config_path=resolved_config,
                seed=seed,
                probe=True,
            )
            print(f"RF-DETR v5 1-epoch probe finished. Best checkpoint: {checkpoint}")
            return
        function_call = train_improved_v5.spawn(
            dataset_dir=dataset_dir,
            config_path=resolved_config,
            seed=seed,
        )
        print(
            "RF-DETR v5 training submitted as a background Modal FunctionCall. "
            f"FunctionCall ID: {function_call.object_id}. "
            "Monitor it in the Modal Dashboard."
        )
        return
    print(f"Training finished. Best checkpoint: {checkpoint}")
