# DVC: plant identification data and artifact verification

The existing DVC `local_storage` remote remains configured at
`../.dvc_storage`. The current plant identification metadata and completed
candidate artifacts are tracked by
`data/datasets/agri_vision_20k/plant_identification.dvc`. It contains CSV/JSON
metadata and model artifacts; original image files are not copied into this
directory. The source archive and processed image index remain under their
existing DVC tracking files.

The current stages validate the saved image index/splits, verify selected plant
and disease candidate records against existing checkpoints and MLflow runs,
build a validation-only drift reference, and write a retraining eligibility
plan. None of these stages trains, promotes, rewrites labels/splits, or records
production observations.

From PowerShell at the project root, activate the existing environment and run
only the plant identification validation stages:

```powershell
& .\.venv314\Scripts\Activate.ps1
dvc repro
dvc metrics show mlops/verification/selected_model_metrics.json
dvc status
```

On environments where DVC cannot write its default user-level cache, use a
project-local temporary cache for that shell session (the project `.dvc/.gitignore`
ignores `.dvc/tmp`):

```powershell
$env:DVC_SITE_CACHE_DIR = (Join-Path (Get-Location) '.dvc\tmp\site-cache')
```

`dvc push` is intentionally not part of this workflow. The configured remote
is local and can be checked without uploading with `dvc status -c`; no remote
transfer is performed by the commands above. The obsolete candidate-1
verification stage and unrestricted legacy training entry point are no longer
runnable. The compatibility command `python -m mlops.training.retrain` only
reports the safety-gate decision. Unrestricted `dvc repro` is safe because the
pipeline contains no training stage.
