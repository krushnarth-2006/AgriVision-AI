# Plant identifier MLflow tracking

The project uses the installed MLflow 3.18.0 with a local SQLite tracking
database at `mlflow.db` and file artifacts under `mlartifacts/` in the project
root. The database stores experiment/run metadata; artifacts include the
existing checkpoint and its training/evaluation evidence. These local runtime
files are ignored by Git.

To import the already completed candidate run (this does **not** train or
modify the checkpoint), run from the project root:

```powershell
& .\.venv314\Scripts\python.exe -m mlops.tracking.log_existing_plant_identifier_run
```

Open the local MLflow UI from the project root:

```powershell
& .\.venv314\Scripts\python.exe -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Then visit `http://127.0.0.1:5000` and select
`AgriVision_AI_Plant_Identification`. The import selects that dedicated
experiment for this command without changing the default experiment used by
existing disease workflows. It records existing evaluation
metrics as test metrics, including per-class precision/recall/F1, and logs the
original configuration, class mapping, training log, confusion matrix,
evaluation report, and checkpoint. It tags the run as `candidate`; importing
does not approve it. If the run is already imported successfully, rerunning the
command returns the existing run ID instead of creating a duplicate.

The training script remains unchanged: starting a new training run is outside
this recovery procedure.
