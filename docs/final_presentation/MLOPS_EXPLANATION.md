# MLOps explanation and demonstration notes

## DVC

Data manifests, selected model artifacts, evaluation metadata, validation references and reports are versioned in the DVC pipeline. The configured remote is local (`../.dvc_storage`). Use read-only checks:

```powershell
.\.venv314\Scripts\dvc.exe status
.\.venv314\Scripts\dvc.exe status --cloud
.\.venv314\Scripts\dvc.exe metrics show mlops/verification/selected_model_metrics.json --json
```

The metrics file contains genuine held-out results: plant accuracy 0.9955785 / macro F1 0.9948108; disease accuracy 0.9867133 / macro F1 0.9822811. They are PlantVillage results, not field accuracy. The obsolete candidate-1 artifact verification stage was removed because selected-candidate lifecycle verification checks current registry records and their existing artifacts. There is no DVC training stage. The legacy `mlops.training.retrain` import path is a read-only compatibility shim; it reports the current gate decision and cannot train or change registry status. DVC still reports pre-existing workspace dependency changes and the separately tracked market/risk files, which were preserved.

## MLflow

Existing experiments are inspectable using `mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5050`. The current database includes plant-identification and unified-disease candidate runs with parameters and metrics. Do not create a demonstration run and present it as training evidence. MLflow local history was readable and the local UI started successfully (`/health` returned HTTP 200); Docker-hosted MLflow was not started.

## Registry and evaluation

`data/model_registry.json` holds candidate versions and SHA-256 references. Read-only verification is `python -m mlops.verification.verify_selected_models`. Current selected plant (`candidate-2`) and disease (`candidate-20261129T233923Z`) remain candidates. The observed checkpoint digests matched registry records. Never treat a candidate result as production diagnosis; approval and activation require the authenticated registry lifecycle.

## Monitoring and drift

Production and demo records use different stores and endpoints. `/model/monitoring/local-demo` identifies its sample data as non-production. `/model/monitoring/drift` compares active production windows to a validation-derived reference. With no active model, it correctly reports no production drift result. Do not describe demo or synthetic data as field monitoring.

## Retraining

`python -m mlops.retraining.workflow` writes an eligibility plan; it does not train. Current plan is `blocked_no_active_baseline`, with `training_performed: false` and `registry_changed: false`. The compatibility command `python -m mlops.training.retrain` returns the same read-only decision.

## CI/CD and containers

`.github/workflows/ci.yml` configures Python 3.12 and Node 22, compilation/syntax, YAML checks, tests, API smoke requests, artifact checks and dependency/source checks. Local YAML parsing succeeds; GitHub Actions was not triggered because no remote is configured. Docker Compose images were built and the frontend, backend and MLflow services were run and checked locally; this is not a public deployment.

## Honest interpretation

The project demonstrates traceability and safety controls locally. It is not a continuously operated production ML service: there is no approved active model, no production drift window, no retraining eligibility, and no remote CI result in this workspace. Held-out scores do not establish real-world performance.

## Execution evidence (1 December 2026)

- Local verification: `python -m pytest -ra` completed with 167 passed; `node --test tests/*.test.cjs` completed with 11 passed; Python compileall, JavaScript syntax checks, `docker compose config --quiet`, and `dvc dag` succeeded. `dvc status` still reports the existing modified `data/market.json` and `data/risk_rules.json` outputs; preserve them.
- Local inference: a real `/route-predict` request ran the existing candidate checkpoints and returned HTTP 200 with `inference_mode=local_candidate_demo`. `/model/monitoring/local-demo` showed prediction, model version/class/confidence/latency, request/error counts, mean latency and `production_data=false`. An empty upload returned HTTP 400 and added `invalid_request`. These are local demo events, not production traffic.
- Docker packaging/integration: built all images. The disease model initially failed closed because the image omitted its registry-referenced evaluation report; that metadata is now copied. Browser upload through the Docker frontend returned HTTP 200 and rendered a maize Common Rust result. All services reached healthy. Frontend-to-backend and backend-to-MLflow service DNS checks passed; the monitoring ledger and MLflow DB persisted across backend restart.
- Browser integration: headless Chrome exercised home/navigation, AI image upload and prediction rendering, chat response, English/Hindi/Marathi selection, Pune manual weather and seven-day forecast, dashboard metrics, and MLflow UI against Docker-hosted URLs. Dashboard counts matched backend totals. No application JavaScript exceptions or failed network loads remained after the favicon fix. MLflow separately probes `/ajax-api/2.0/mlflow/users/current`, which returns 404 because this deployment has authentication disabled; the MLflow UI and tracking APIs loaded.
- Dependency checks: full transitive `pip-audit` of `requirements-ci.txt` found no known vulnerabilities; direct pinned runtime requirements also audited clean. Full local environment audit found dev pin `diskcache==5.6.3` (DVC cache dependency), advisory `PYSEC-2026-2447`; the configured package index did not offer fixed 5.6.4, so this remains an open dev-environment security action. The audit could not resolve local CPU Torch/Torchvision wheels from PyPI. No broad dependency upgrade was made.
- Secret checks: no Google API key, common private-key, or token pattern was found in source; `.env` and `.env.docker` are excluded from Docker context and Git, and `.env.example` contains blank credential values. The scan is pattern-based, not proof that every possible credential format is absent.
- Remote CI: GitHub CLI is not installed and no remote execution result was available. The workflow now includes frontend tests, Compose validation, and audits of CI/runtime/development requirement pins; no remote run is claimed. The dev audit will fail while the vulnerable diskcache pin remains.

Concept drift is a change in the relationship between inputs and correct labels. It requires timestamped ground-truth outcomes joined to predictions so performance can be compared over time. Current reports leave performance degradation unavailable without verified labels; input or prediction distribution change alone is not concept drift.
