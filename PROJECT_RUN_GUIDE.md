# AgriVision AI — Windows demo and MLOps run guide

## What the demo runs

The scanner uses the existing 14-class plant identifier Candidate-2, then the existing 32-class unified disease candidate for the nine plants represented in its verified training data. Neither model is approved or active. Candidate disease inference is off by default and can be enabled only for a local demonstration with the two explicit flags below. The production registry lifecycle and registry administrator authentication are unchanged.

Results show the model's predicted class and confidence. Confidence is not accuracy. Guidance is keyed to the exact disease taxonomy ID. The source-backed catalog currently covers all 25 disease labels in taxonomy 1.2.0 and links to agricultural extension, university IPM, or government references. It reports symptoms, causes, prevention, and treatment/management only at the level supported by those sources. The grape Isariopsis leaf spot entry explicitly says disease-specific treatment advice was not present in its cited scouting source; seek local extension guidance. Do not treat a model label as a confirmed field diagnosis, and always follow local advice and current product labels.

## Install on Windows PowerShell

Run commands from the repository root. Python 3.14 is the locally exercised Windows environment. The container and GitHub Actions use Python 3.12.

```powershell
py -3.14 -m venv .venv314
Set-ExecutionPolicy -Scope Process Bypass
.\.venv314\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev-py314.txt
```

The pinned development requirements include the locally exercised CPU PyTorch, Transformers, FastAPI, DVC, MLflow, and test tools. The existing checkpoints and their required class maps must be present at the paths recorded in `data/model_registry.json`; this setup does not download datasets or train models.

## Start the backend for the local candidate demo

Use a dedicated PowerShell window:

```powershell
$env:AGRIVISION_DEMO = '1'
$env:AGRIVISION_LOCAL_DISEASE_DEMO = '1'
$env:AGRIVISION_RUNTIME_DIR = (Join-Path $PWD 'data\local-demo-runtime')
$env:AGRIVISION_MONITORING_ENABLED = '1'
python -m uvicorn app:app --app-dir backend --host 127.0.0.1 --port 8000
```

The app verifies the configured candidate's evaluation report, checkpoint SHA-256, registry metadata, and class mapping before loading it. This does not modify the registry or mark either model approved/active. Keep the server bound to `127.0.0.1`; do not enable these flags on a public deployment. For production configuration, leave `AGRIVISION_LOCAL_DISEASE_DEMO` unset or `0` and require the normal authenticated lifecycle before disease routing.

Check readiness and the API docs:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/ready
Start-Process http://127.0.0.1:8000/docs
```

`/ready` reports the plant model and whether the local candidate demo flag is enabled. `disease_diagnosis_available` means an approved active disease model exists; it stays false while the current candidate is only used in local-demo mode.

## Start the frontend

Open a second PowerShell window at the repository root:

```powershell
python -m http.server 5500 --bind 127.0.0.1
```

Open <http://127.0.0.1:5500/ai.html>. Upload a clear JPG, PNG, or WEBP leaf image. Disease output is available only if Candidate-2 identifies one of the nine supported disease plants with sufficient confidence and the disease candidate returns sufficient confidence. Other plants, uncertain predictions, or an unavailable model return a clear no-diagnosis message. Stop each server with `Ctrl+C`.

## Docker Compose

Docker Engine must be running. The Compose backend port is bound to loopback. From PowerShell:

```powershell
$env:AGRIVISION_DEMO = '1'
$env:AGRIVISION_LOCAL_DISEASE_DEMO = '1'
docker compose config --quiet
docker compose up --build
```

Use `http://127.0.0.1:5500/ai.html` for the frontend, `http://127.0.0.1:8000/docs` for the backend, and `http://127.0.0.1:5050` for MLflow. All host ports are loopback-bound. The runtime registry and demo monitoring log persist in the `agrivision-data` volume. The MLflow SQLite store and artifacts persist in `agrivision-mlruns`. The model artifacts are packaged from the existing local candidate directories. If `docker info` cannot connect to the engine, start Docker Desktop and rerun these commands; static Compose validation alone is not a build or startup test.

## Demonstrate DVC data and model versioning

```powershell
& .\.venv314\Scripts\dvc.exe status -c
& .\.venv314\Scripts\dvc.exe status data/datasets/agri_vision_20k/plant_identification.dvc data/datasets/agri_vision_20k/unified_disease_model_artifacts.dvc
& .\.venv314\Scripts\dvc.exe metrics show mlops/verification/selected_model_metrics.json --json
```

The selected metrics command targets existing genuine candidate evaluation metrics. The obsolete candidate-1 verification stage was removed; selected candidate integrity is checked by the lifecycle stage. The pipeline contains dataset validation, candidate verification, validation-reference generation, and the retraining safety-plan stage; it contains no training stage. The legacy `mlops.training.retrain` entry point is now a read-only compatibility shim. `dvc repro retraining_safety_plan` only evaluates eligibility and writes the plan.

The two artifact manifests contain 28 plant-identifier files and 87 unified-disease files. `dvc status -c` checks the configured local remote/cache synchronization. It is safe to inspect, but do not use pull/checkout to resolve workspace modifications without first preserving them.

## Demonstrate MLflow experiment tracking

Existing runs are stored in the repository-root `mlflow.db` SQLite database, with artifacts in `mlartifacts/`. Start the read-only UI:

```powershell
& .\.venv314\Scripts\mlflow.exe ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5050
```

Open <http://127.0.0.1:5050>. Existing experiments include `AgriVision_AI_Plant_Identification` and `agrivision-unified-disease-candidates`. Inspect the recorded parameters, metrics, runs, and model artifacts there. The app itself does not create training runs.

## Inspect registry and model evaluation

With the backend running, open:

```powershell
Start-Process http://127.0.0.1:8000/model/versions
Start-Process http://127.0.0.1:8000/model/contract/active
```

`/model/versions` includes candidate metadata; `/model/contract/active` lists only verified active contract models. Current models remain candidates. Detailed genuine evaluation reports, including per-class metrics and confusion matrices, are:

- `data/datasets/agri_vision_20k/plant_identification/model_artifacts/run_20261130_054401/evaluation_report.json`
- `data/datasets/agri_vision_20k/plant_identification/model_artifacts/run_20261130_054401/confusion_matrix.csv`
- `data/datasets/agri_vision_20k/unified_disease_model_artifacts/run_20261129_214703/evaluation_report.json`
- `data/datasets/agri_vision_20k/unified_disease_model_artifacts/run_20261129_214703/confusion_matrix.csv`

The corresponding registry versions and checkpoint SHA-256 values are recorded in `data/model_registry.json`. Read-only integrity verification:

```powershell
python -m mlops.verification.verify_selected_models
```

## Demonstrate monitoring and drift

The dashboard at <http://127.0.0.1:5500/dashboard.html> separates genuine production plant monitoring, active-model drift, and local candidate-demo events. The local endpoint is:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/model/monitoring/local-demo
Invoke-RestMethod http://127.0.0.1:8000/model/monitoring/drift
```

Demo events are stored separately in `data/local-demo-runtime/local_demo_predictions.jsonl`; they contain class/model IDs, confidence, time, latency, and safe failure categories, but no image bytes, filenames, or user identifiers. They are marked non-production and are not used as ground truth. Drift compares active model production distributions with a deterministic validation-only reference. No active model means production drift has no report; drift does not establish accuracy or degradation.

## Demonstrate CI

The workflow is `.github/workflows/ci.yml`; it runs on pushes and pull requests, installs pinned Python 3.12 dependencies, checks Python/JavaScript/configuration, runs tests and API smoke checks, and validates available checkpoint artifacts. It does not train models or fetch PlantVillage. GitHub-hosted execution requires the workflow and required source/artifacts to be pushed to a GitHub branch; no remote run has been claimed from this local workspace.

## Demonstrate the retraining safety workflow

This command runs only the evidence gate and writes a plan; it does not train or register a model:

```powershell
python -m mlops.retraining.workflow
Get-Content mlops/retraining/retraining_plan.json
```

Current candidates are not an active production baseline, so the plan reports `blocked_no_active_baseline`. Future retraining requires a verified active baseline, labeled/version-matched evidence, an approved dataset manifest with hash and duplicate-group split checks, a separate run/checkpoint, and the explicit authenticated registry lifecycle.

## Local demo limits

- Candidate predictions are demonstrations, not production diagnoses or field-performance proof.
- The plant identifier has 14 trained classes; the project catalogue has 17 plants.
- The disease candidate covers nine plants and 32 disease/healthy classes.
- Disease guidance is maintained separately from legacy chat content in `data/disease_knowledge.json` and keyed to the unified disease taxonomy. If a taxonomy label is added without verified guidance, the result UI continues to show the unavailable-guidance message.
- Do not interpret confidence as accuracy, and confirm disease/treatment decisions with a local agricultural expert.

## Krishi Saathi voice and report actions

Krishi Saathi offers exactly English (`en-IN`), Hindi (`hi-IN`) and Marathi (`mr-IN`). Speech recognition depends on browser support, microphone permission, network access where the browser requires it, and an available recognition service. If recognition is unavailable or permission is denied, type the question normally. Recognized speech is placed in the input for review; it is not sent automatically.

Spoken replies prefer a browser voice with the selected locale. English requests (`en-IN`) may use another installed English voice (for example `en-US`); the utterance locale is set to that voice's locale. Hindi requires `hi-IN` and is never spoken through an English voice. Marathi uses exact `mr-IN` or the backend provider fallback. If the required local voice is missing, the backend can use Google Cloud Text-to-Speech. The configured voice names are `en-IN-Standard-A`, `hi-IN-Standard-A` and `mr-IN-Standard-A`; Google lists these in its [supported voice catalog](https://docs.cloud.google.com/text-to-speech/docs/list-voices-and-types). Configure `GOOGLE_CLOUD_TTS_API_KEY` in the backend environment, enable the Cloud Text-to-Speech API and billing, then restart the backend. Without a matching local voice or configured cloud key, text chat remains available and a localized speech error is shown. The speaker status changes to ?Speaking? only when the browser raises the utterance `start` event or cloud audio playback starts.

For a Chrome voice check, open DevTools Console and run `speechSynthesis.getVoices().map(v => ({name:v.name, lang:v.lang}))`. The Chrome installation inspected for this task has Google US English (`en-US`) and Google Hindi (`hi-IN`); it has no `en-IN` or `mr-IN`. English therefore uses the installed English fallback and Hindi uses the native Hindi voice. The headless browser emits no speech start event, so audible playback still needs one physical-speaker check in normal Chrome. Click the speaker once to enable replies, then send an English and a Hindi question. If using the Google fallback, post `{"text":"??????","lang":"hi"}` or `{"text":"Hello","lang":"en"}` to `http://127.0.0.1:8000/chat/speech`; after configuration the response should be `audio/mpeg`. A browser voice list or successful API response alone does not prove that a person heard audio.

The disease report action uses the latest scan result and its verified guidance fields. Weather actions use locally saved weather and the project's rule-based risk summary when present. Crop prices in the assistant are demonstration sample prices, not live mandi rates.

## Hindi and Marathi responses, voice and locations

Hindi and Marathi chat replies, including all disease guidance fields and the latest scan report action, pass through Google Cloud Translation on the backend. The original English disease knowledge base and citations remain intact. Configure `GOOGLE_CLOUD_TRANSLATE_API_KEY` and enable/bill the Google Cloud Translation API. Until configured, the assistant shows a translated-language service-unavailable notice rather than English disease advice. Never put either Google key in frontend files.

The Weather & Risk page is preserved in its original direct-browser form: it uses the original city selector or browser GPS coordinates to request Open-Meteo current conditions and a seven-day forecast. Crop risk is calculated from those returned values with the existing project rules. The page does not use the newer GeoNames autocomplete/reverse-geocoding implementation.
