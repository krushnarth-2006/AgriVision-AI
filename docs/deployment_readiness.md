# Deployment packaging and runtime

## Docker package

The backend image uses Python 3.12, matching `Dockerfile`; the local development
environment currently uses Python 3.14, so local test success does not replace a
build on the target runtime. The container installs `requirements-runtime.txt`,
which includes PyTorch and Transformers, plus MLflow 3.18.0 and PyYAML. The
MLflow pin keeps the API and tracking service on the same database-compatible
version. This is intentionally a CPU inference image; no training command runs.

The image copies the selected plant and disease candidate artifacts, registry,
plant catalogue, disease taxonomy and guidance, plus risk and market JSON files
read by the backend at runtime. `.dockerignore` excludes DVC dataset payloads and
re-includes only selected candidate artifact directories. Build requires those
existing artifact directories to be present in the build context. The build does
not run `dvc pull`, download images, or recreate a missing model.

The default Compose configuration keeps `AGRIVISION_DEMO=1` for the separate,
unbundled legacy disease model. This does not change plant identification: the
plant endpoint loads the included candidate CNN. Disease `/predict` remains
disabled in this mode; enabling the legacy remote disease model needs its own
model provenance and runtime validation.

## Start and verify locally

Create `.env.docker` only if local overrides or the optional Gemini integration
are needed. It is excluded from Git and the Docker build context. Do not put
credentials in `docker-compose.yml` or the image. The env file is optional.

```powershell
docker compose up --build -d
docker compose ps
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8000/ready
```

`/health` is a liveness check. `/ready` loads and validates the registered plant
checkpoint and returns HTTP 503 if the candidate cannot load. Docker health
checks use `/ready`, so the backend is not considered healthy until the CNN is
available. The endpoint does not promote or approve the candidate.

## Persistent state

Compose uses named volumes that survive normal container replacement and
`docker compose down`:

- `agrivision-data` stores `/app/data/model_registry.json`, the packaged model
  run, `plant_prediction_log.jsonl`, and the legacy disease prediction log.
- `agrivision-mlruns` stores `/mlruns/mlflow.db` and `/mlruns/artifacts`; both
  containers mount it at the same path. MLflow uses SQLite rather than the
  unsupported plain directory backend store.

Do not use `docker compose down -v` if these records are needed. The registry
volume is initialized from the image on first creation. Existing volumes keep
their registry and checkpoint across image upgrades; updating model artifacts
or registry metadata then requires an explicit, reviewed migration. No host
Windows paths are embedded in the MLflow URI.

## Frontend API address

The frontend uses the local backend default only for `file:`, `localhost`, and
`127.0.0.1` development. On a deployed web origin it uses the same origin, which
expects a reverse proxy to route API paths to this backend. For a separately
hosted API, set `window.AGRIVISION_API` before loading `js/script.js` and
`js/chat.js`, for example:

```html
<script>window.AGRIVISION_API = "https://api.example.invalid";</script>
```

The backend currently allows cross-origin requests broadly. Production hosting
should restrict origins at the reverse proxy or configure an explicit CORS
allowlist before exposing it publicly.
