# Training a variant on Modal

> **Repo Standard Alignment (`TSV2026-122`)**: This repository standardizes on `rfdetr[train,loggers]==1.11.2`, `torch==2.6.0`, `torchvision==0.21.0`, `transformers>=5.1`, `max_epochs=80`, `patience=10`, `imgsz=640`, `batch_size=16`, `seed=42`, Modal Volume `rfdetr-storage` mounted at `/vol`, and entrypoint `train_model/modal_train.py` (`--mode baseline | improve | improve_v2` with `--config-path /workspace/config/<file>.yaml`). The notes below from the parallel `v8 / 1.10.1` branch are kept as reference patterns for smoke/probe/recipe checks.

Base a new script on the newest one, `modal_rfdetr_m_decoupled_eiou_lqh_qar.py` (~1,000 lines,
cleanest structure). The older 3,000-line scripts embed patch code inline. Don't copy that style:
import the patch module instead.

## What to change when copying

| Item | Value |
|---|---|
| `app = modal.App(...)` | `rfdetr-m-<name>-a100` |
| `EXPERIMENT_STEM`, `EXPERIMENT_NAME` | used in run dir names `<stem>[_probe]_s<seed>_a100_<timestamp>` |
| `import rfdetr_<name>_patch as rp` and `.add_local_python_source("rfdetr_<name>_patch")` | the patch is shipped as a module, so training and eval share one file |
| `config["model"]` | patch id, features, every new hyperparameter |
| `--ablation` / `--features` CLI arg | resolves to the feature dict (see `tests/test_rfdetr_vfl_ciou_droppath.py` for the `full` / `native` / `no_<x>` convention) |
| technique-specific selection (QAR beta, soup) | remove if not needed; keep it on **validation** |

Keep these unchanged unless the recipe *is* the experiment:
`EXPECTED_COCO_CLASSES`, `BASELINE_ANNOTATION_SHA256` (train `bafae528…`, valid `6f2c4987…`,
test `d7f69d3b…`), the `/data/dataset.zip` extraction and hash check, the A100 assertion,
`_set_reproducibility(seed)`, and the training call:

```python
model.train(dataset_dir=..., epochs=60, early_stopping=True, early_stopping_patience=<10 or 14>,
            early_stopping_min_delta=1e-4, early_stopping_use_ema=True, best_model_metric="map",
            batch_size=16, grad_accum_steps=1, lr=1e-4,
            lr_scheduler="torch.optim.lr_scheduler.ReduceLROnPlateau",
            lr_scheduler_kwargs={"mode": "max", "factor": 0.5, "patience": 4, "threshold": 1e-4,
                                 "threshold_mode": "abs", "cooldown": 1, "min_lr": 5e-6},
            lr_scheduler_interval="epoch", lr_scheduler_monitor="val/mAP_50_95",
            weight_decay=1e-4, resolution=640, num_workers=4, eval_interval=1,
            run_test=False, seed=seed, amp_dtype="bf16", tensorboard=True, wandb=False)
```

The baseline used patience 10. The decoupled recipe used 14. Whichever you pick, the
comparison baseline must have been trained with the same value, or the difference has to
be reported as a recipe change.

`run_test=False` is deliberate: test scoring belongs to `common_evaluate.py`.

## Image

```python
image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04", add_python="3.10")
    .apt_install("libgl1", "libglib2.0-0", "git")
    .pip_install("torch==2.5.1", "torchvision==0.20.1", "rfdetr[train,loggers]==1.10.1",
                 "transformers==5.1.0",          # newer 5.x removes BackboneConfigMixin
                 "pycocotools==2.0.8", "pandas==2.2.3", "pyyaml==6.0.2", "pillow==11.0.0",
                 "matplotlib==3.9.2", "seaborn==0.13.2", "tqdm==4.67.1", "tensorboard==2.18.0",
                 "supervision")
    .add_local_python_source("rfdetr_<name>_patch")
)
```

Volumes: `faster-rcnn-data` mounted at `/data` (holds `dataset.zip`), `faster-rcnn-runs` at
`/runs`. Call `runs_volume.commit()` in a `finally:` after training, and again after the final
artifacts are written.

## Run outputs the evaluator expects

Write into `/runs/<run_name>/`:
- `experiment_config.json` + `rfdetr.yaml`: the full config, with dataset hashes and runtime versions
- `rfdetr_train_output/`: RF-DETR's raw output (`checkpoint_best_ema.pth`, logs)
- `checkpoints/best_<stem>.pth`: the final selected weights
- `common_evaluate_entry.json`: the `models_config.json` entry: `weights` (the `/runs/...`
  path), `reference_checkpoint_sha256`, `architecture_patch`, `features`, `patience`
- `summary.json`: val mAP of the selected weights and runtime
- `plots/`: training curves

At the end, print the next command (`modal run common_evaluate.py::evaluate_<name> --run-name <run>`).

## Command ladder

```powershell
.\.venv_modal310\Scripts\modal.exe run modal_rfdetr_m_<name>.py --smoke-test-only
.\.venv_modal310\Scripts\modal.exe run modal_rfdetr_m_<name>.py --probe --max-epochs 1
.\.venv_modal310\Scripts\modal.exe run --detach modal_rfdetr_m_<name>.py --seed 42
.\.venv_modal310\Scripts\modal.exe run --detach modal_rfdetr_m_<name>.py --seed 7
.\.venv_modal310\Scripts\modal.exe run --detach modal_rfdetr_m_<name>.py --seed 123
```

A full run is a multi-hour A100 job (the function timeout is 14 h), so state the cost before
launching several seeds. Guard full runs in code: if not
`probe`, require `max_epochs == 60` and a full validation split, so a probe setting cannot
leak into a reported run.

## Known failures

| Symptom | Cause / fix |
|---|---|
| `ImportError: cannot import name 'BackboneConfigMixin'` | unpinned transformers; pin `5.1.0` |
| Run works only from a cached image layer | same as above: older scripts did not pin |
| Research branch weights all zero after training | the branch was never registered as a submodule, or the optimizer did not include it; check smoke-test step 3 |
| Loss term ~1e-3 of expected | RF-DETR box-count division; see `rfdetr-internals.md` |
| Baseline run folder missing from `faster-rcnn-runs` | it was deleted; the checkpoint was re-uploaded from `models/RFDETR_Medium/` (SHA `499212a3…`). Recorded config lives in `BASELINE_RECORDED_CONFIG` in `modal_rfdetr_m_aspp_egm_dqcd.py` |
| Modal gave A100-80GB instead of 40GB | accuracy is fine; for latency, evaluate baseline and variant in the same call |
