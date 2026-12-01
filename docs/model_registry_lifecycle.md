# Model registry lifecycle

The registry stores two separate collections in `data/model_registry.json`:

- `models` is the legacy disease-model metadata used by existing endpoints. New
  legacy registrations remain inactive; activation through that registration
  path is disabled.
- `contract_models` stores versioned plant-identification and disease-specialist
  contracts. Each contract identifies its task, model type, taxonomy, ordered
  classes, checkpoint digest, evaluation report, metrics, and MLflow run.

Strict contract transitions are:

```text
candidate -> validated -> approved -> active -> deprecated
     |            |           |
     +-> rejected  +-> rejected
```

Validation checks the checkpoint digest and, for the plant-identification CNN,
the safe PyTorch payload type, architecture, output class count, class mapping,
and taxonomy. It also checks the referenced genuine evaluation report and
requires its metrics, task version, checkpoint, and taxonomy to match the
registered record. Approval and activation each require an authenticated,
identified registry actor. Only `active` contract models are eligible for
strict disease routing.

Mutating API requests require both server configuration and caller identity:

```powershell
$env:AGRIVISION_REGISTRY_ADMIN_TOKEN = "<secret-from-your-secret-store>"
$headers = @{
  Authorization = "Bearer $env:AGRIVISION_REGISTRY_ADMIN_TOKEN"
  "X-Registry-Actor" = "<named-operator>"
}
```

The token is never stored in the registry or source files. Mutation endpoints
return `503` when the server token is unset and reject missing or invalid bearer
tokens. The existing plant identifier remains a `candidate` and is not
promoted by startup or inference. Its inference endpoint loads the versioned
checkpoint named in its registry contract and reports the candidate status.
