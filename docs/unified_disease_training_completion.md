# Unified disease model training completion

**Run date:** 30 November 2026  
**Run:** `run_20261129_214703`  
**Decision:** registered as a candidate; not approved or active.

## Data and training

The training pipeline validated the proposed PlantVillage manifest before training. It verified 38,162 decodable image paths across 32 classes, the grouped split counts (26,714 train, 5,728 validation, 5,720 test), zero duplicate-group split leakage, and exclusion of 149 quarantined rows and 1,676 pest rows. Manifest SHA-256: `c6fb4f1c83b7d1593e55c6cd53344c3f1f171eedd465f41a34382771356a1f1c`.

A small ResNet-style classifier was trained from scratch on CPU, with 128×128 input and no pretrained weights. Training stopped at epoch 35 after the minimum 30 epochs and three validation macro-F1 non-improvements. Epoch 32 was selected as the best checkpoint. Total recorded training time: 7,120 seconds (about 1 hour 59 minutes).

## One-time held-out test evaluation

| Metric | Result |
| --- | ---: |
| Evaluated images | 5,720 |
| Accuracy | 0.986713 (98.67%) |
| Macro precision | 0.980925 |
| Macro recall | 0.983899 |
| Macro F1 | 0.982281 |
| Test loss | 0.041262 |

There were 76 errors. The lowest per-class F1 values were Maize gray leaf spot (0.9057, support 77), Potato healthy (0.9167, support 23), and Maize northern leaf blight (0.9452, support 147). The small Potato healthy test support and the PlantVillage-only evaluation limit confidence about field performance. Confidence scores are not real-world accuracy estimates.

The detailed per-class metrics and confusion matrix are in the run's `evaluation_report.json` and `confusion_matrix.csv`.

## Registry and application state

- Registry model: `shared.disease.unified.plantvillage9`, version `candidate-20261129T233923Z`.
- Task: `unified_disease_classification`; taxonomy: `1.2.0`; 32 classes.
- Checkpoint: `data/datasets/agri_vision_20k/unified_disease_model_artifacts/run_20261129_214703/best_model_bundle/model.safetensors`.
- Checkpoint SHA-256: `0cef28cad387aefcbd2455de26ed78a439b9da59efd2c2f5700265ec6ed2c787` (verified against the registered digest).
- Local MLflow run: `7d559c603c9a473c903125597a80063a`.
- The existing 14-class plant identifier remains `candidate-1`; no existing model checkpoint was overwritten. No model was approved or activated.
- The router supports the unified classifier through the existing `/route-predict` path, but candidate models are deliberately not routable. A human must review the evidence and explicitly complete the registry lifecycle before production inference can use this classifier. Automatic plant identification is likewise unavailable while Candidate-1 remains a candidate.
- Plant taxonomy/catalog remains at 17 plants. Disease classes cover only the nine proposed plants; this does not make disease predictions available for every catalog plant.

## Verification and limits

- Full test suite: **96 passed**.
- Python compile check: passed.
- `git diff --check`: passed; Git emitted only LF-to-CRLF working-copy warnings.
- Artifact checksum and candidate registry metadata: passed.
- DVC commands could not open the local DVC database (`unable to open database file`); DVC reproducibility was not verified in this environment.
- No production API request was run against this candidate, since doing so would require bypassing the approval gate. Docker availability/build and live browser behavior were not established by this run.
- No field accuracy, calibration, drift, or real-world performance is claimed.

## Final integration verification (30 November 2026)

### Model artifacts and preprocessing

Both candidate records passed `validate_model_record`, the saved genuine evaluation evidence check, and the task-specific artifact verifier. Their registered SHA-256 values match their checkpoint files:

| Model | Version | Classes | Checkpoint SHA-256 | Status |
| --- | --- | ---: | --- | --- |
| `shared.plant.identifier.plantvillage14` | `candidate-1` | 14 plants | `b3263233478dba84cf8b58972f0cd2f86f8c0091d2e8363c2689f6f35b3ce658` | candidate |
| `shared.disease.unified.plantvillage9` | `candidate-20261129T233923Z` | 32 labels | `0cef28cad387aefcbd2455de26ed78a439b9da59efd2c2f5700265ec6ed2c787` | candidate |

The plant identifier run metadata has the same ordered 14-class mapping as the checkpoint and uses the training path's 64×64 RGB, bilinear resize, float32 `/255`, CHW and ImageNet normalization. The disease bundle's `id2label` has the same ordered 32-label mapping as the registry. Its saved processor is RGB, 128×128, rescale `1/255` and ImageNet normalization. A direct parity check on a validation image measured a maximum absolute tensor difference of `2.384185791015625e-07` between the saved processor and training preprocessing.

### Candidate-only inference smoke test

`python -m mlops.verification.smoke_candidate_inference` completed successfully using selected validation split images only; it made no registry transition and did not use training or test images. It loaded both candidate models and routed disease labels through the unified classifier conditioned on the predicted plant. The smoke results exposed important plant-model limitations: the selected Grapes disease image was predicted as Apple at confidence `0.789167`; Potato disease was predicted as Soybean at `0.587763`; and several correct plant results were below the 0.65 abstention threshold. One heavily blurred example still received confidence `0.977998`, proving confidence is not blur detection. The API therefore rejects severe blur with a conservative image-sharpness heuristic, but this is not a comprehensive blur or out-of-distribution detector.

The backend `/route-predict` endpoint remains registry-gated and will return no disease diagnosis while the disease model is a candidate. `/identify-plant` continues to return a visibly candidate-labeled Candidate-1 result, but that result is not treated as approved. The scanner first shows that plant suggestion; to request a disease check, a person must select the plant from the disease model's nine supported plants. This prevents the candidate plant prediction from being treated as confirmed ground truth. `/route-predict` will not serve disease predictions from the disease candidate until an authorized lifecycle transition makes it active. The 17-plant catalog is preserved; disease coverage is limited to the candidate's nine plants, and neither model is represented as approved for all 17.

The router response now includes plant display name, disease/healthy/uncertain result type, confidence, plant-model version, disease-model version and status. It enforces that a returned disease taxonomy label belongs to the selected plant. Low disease confidence abstains without returning a label. No new treatment recommendations are generated.

### Upload, frontend, monitoring and registry checks

- Uploads share a validator for declared MIME type, matching decoded format, non-empty body, 10 MiB limit, minimum dimensions, dimension/pixel cap, successful decoding and severe blur screening. Images and filenames are not logged.
- Cross-origin API access defaults to the two local frontend origins. Set `AGRIVISION_CORS_ORIGINS` to a comma-separated allowlist for a deployed frontend; wildcard origins are not enabled by default.
- The frontend provides the confirmation flow and a useful no-diagnosis response while the model remains candidate. It does not imply disease support for the other eight catalog-only/unsupported plants.
- Production plant-identification monitoring now collects neither successes nor failures unless the corresponding model is active. Candidate, demo and test requests are excluded. The dashboard states when no active model is serving and when there are no genuine production records.
- No lifecycle transition was attempted. Both candidates remain candidates; authorized human review and approval/activation are still required.
- Local MLflow run `7d559c603c9a473c903125597a80063a` is `FINISHED` in experiment ID `2`, with the recorded test metrics and nine candidate artifacts present. The existing plant run ID is unchanged.

### DVC, CI, Docker and regression results

- DVC needed a workspace-local site cache because the default Windows site-cache location was not writable in this execution environment. The ignored `.dvc/config.local` setting `core.site_cache_dir = .dvc/tmp/site-cache` fixes DVC database initialization without changing the configured remote. The current pipeline has dataset validation, selected-model lifecycle verification, validation-only drift reference generation and a retraining safety plan; it has no legacy evaluation or training stages. `dvc repro` completed with all stages up to date. `dvc status` still reports the pre-existing modified DVC-tracked market/risk files and other changed workspace dependencies; those were preserved.
- Local CI-equivalent Python compilation, Node syntax checks and the full pytest suite passed. The GitHub Actions workflow itself was not run by GitHub in this environment.
- Docker CLI is installed, but the Docker daemon pipe is unavailable, so image build and container smoke test could not run. The Dockerfile now packages the unified disease bundle as well as Candidate-1; do not claim that package was built.
- `git diff --check` passed (Git only emitted line-ending conversion warnings).
- Full regression suite: **101 passed**.

### Run commands (PowerShell, repository root)

Start the API in the safe demo configuration (legacy disease predictions stay disabled; model candidate gates remain in force):

```powershell
$env:AGRIVISION_DEMO = "1"
$env:AGRIVISION_CORS_ORIGINS = "http://127.0.0.1:5500,http://localhost:5500"
.\.venv314\Scripts\python.exe -m uvicorn app:app --app-dir backend --host 127.0.0.1 --port 8000
```

In a second terminal, serve the static frontend and open `http://127.0.0.1:5500/ai.html`:

```powershell
.\.venv314\Scripts\python.exe -m http.server 5500 --bind 127.0.0.1
```

The API health endpoint is `http://127.0.0.1:8000/health`; plant checkpoint readiness is `http://127.0.0.1:8000/ready`. A ready checkpoint is still a candidate and therefore is not equivalent to model approval or disease prediction availability.
