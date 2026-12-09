# Test evaluation with `Common_Evaluate/common_evaluate.py`

> **Repo Standard Alignment (`TSV2026-122`)**: This repository standardizes on protocol **`common-coco-v7-640-b1`**, `rfdetr==1.11.2`, `torch==2.6.0`, `torchvision==0.21.0`, `transformers>=5.1`, Modal Volume `rfdetr-storage` (`/vol`), dataset `/vol/datasets/completed-project-5/coco` (1,481 test images, 32 classes), and entrypoint `Common_Evaluate/common_evaluate.py`. Archived evaluation results live in `experiments/v1/` and `experiments/v2/`. Never compare `v7` results against `v8` results directly.

## Protocol (do not change per experiment)

- Name `common-coco-v7-640-b1` (canonical for this repo; `common-coco-v8-640-b1` below refers to the parallel `rfdetr==1.10.1` branch).
  `models_config.json`). The protocol id hashes the settings. The current id begins `4254ff732129`.
- `pycocotools.COCOeval` bbox. Prediction conf threshold 0.0, max 100 detections per image,
  640×640, batch 1, 10 warm-up runs. Precision/Recall/F1 at operating conf 0.55, IoU 0.5.
- Test split: 1,481 images, annotation SHA-256 `d7f69d3b…`, 32 classes (junk class with 0
  annotations dropped).
- GFLOPs column = `thop.profile()/1e9` (MACs, historical name). Don't mix it with 2×MACs numbers.
- Result files from different protocol versions (v7 vs v8) are **not** comparable. The
  evaluator hash and the rfdetr version differ. `scripts/compare_results.py` refuses them.
- Test numbers come only from here. No `rfdetr` built-in test eval, no numbers from training
  logs, no cached evaluator from an older protocol.

## Registering a new variant (seven places)

Use the decoupled-quality integration as the reference. Search `common_evaluate.py` for
`DECOUPLED_QUALITY_PATCH_ID`.

1. **Constants**: `<NAME>_PATCH_ID = "rfdetr_m_<name>_v1"` and `<NAME>_PATCH_FILE = "rfdetr_<name>_patch.py"`.
2. **`REQUIRED_MODEL_KEYS`**: add the model key, e.g. `RFDETR_M_<Name>`. Then bump
   `benchmark_settings.expected_num_models` in `models_config.json`.
3. **`REQUIRED_MODEL_ROUTES`**: `"RFDETR_M_<Name>": ("rfdetr", {"rfdetr_medium"})`.
4. **`validate_configuration` → `allowed_patches`**: map the key to its patch id.
5. **Image**: `image = image.add_local_file(os.path.join(CURRENT_DIR, <NAME>_PATCH_FILE), remote_path=f"/root/{<NAME>_PATCH_FILE}")`.
6. **`RFDETRAdapter.__init__`**: a branch for the patch id that
   - uninstalls any previously installed patch family (several models run in one process),
   - loads the module from `CURRENT_DIR` or `/root` with `importlib.util.spec_from_file_location`,
   - checks `module.PATCH_ID`,
   - calls `install(features=...)` with the features recorded in the run's config (never
     hard-code a different set than the one trained),
   - records `self.architecture_patch_sha256 = sha256_source_file(patch_path)`,
   - after `from_checkpoint`, calls the strict verification and raises if it fails.
7. **Entrypoint**: `evaluate_<name>(run_name, only_new=False)`. Read
   `/runs/<run>/common_evaluate_entry.json` from `runs_volume`, update the model entry
   (`weights`, `reference_checkpoint_sha256`, `enabled=True`), call `validate_configuration`,
   and evaluate `["RFDETR_Medium", key]` together via `evaluate_models_cloud.remote(...)`.
   Save outputs under `modal_results/Results_RFDETR_<Name>/<run_name>/`.

Plus the `models_config.json` entry:

```json
"RFDETR_M_<Name>": {
  "display_name": "RF-DETR-M + <techniques>",
  "family": "rfdetr", "model_type": "rfdetr_medium", "model_class": "RFDETRMedium",
  "architecture_patch": "rfdetr_m_<name>_v1",
  "label_offset": 0, "imgsz": 640, "weights": "", "patience": 10, "enabled": false
}
```

Leave `enabled` false in git. The entrypoint enables it for its own call.

## Running

```powershell
.\.venv_modal310\Scripts\modal.exe run common_evaluate.py::evaluate_<name> --run-name <run_name>
```

Outputs per model: `result_<KEY>.json` (headline metrics, protocol, provenance, per-class),
`<KEY>_coco_predictions.json.gz` (input to the bootstrap), `<KEY>_test_per_class_metrics.csv`,
plus summary tables and charts for the pair.

## Before trusting a result

- `result_*.json` → `model_provenance` has the expected checkpoint SHA and
  `architecture_patch_sha256` for the patch file you think you trained with. If the patch
  file was edited after training, the hash will not match the training-time file. Say so.
- Baseline in the same output folder re-scores at 0.8815 (±0.0001). If it doesn't, the
  protocol or the dataset changed. Stop and find out why.
- Latency is comparable only within one call (same container, same GPU model).
