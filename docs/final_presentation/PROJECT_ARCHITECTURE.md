# AgriVision AI architecture

## Request path

```text
Browser pages (index, ai, dashboard, weather, about, contact, team)
  ├─ js/script.js: scan upload, plant and disease result UI, weather/location UI
  ├─ js/chat.js + js/chat-voice.js: Krishi Saathi widget and browser speech
  └─ css/v3.css: widget styling
              │ HTTP / multipart
              ▼
FastAPI backend/app.py
  ├─ /route-predict → plant identification → supported plant check
  │                 → approved disease router OR opt-in local candidate demo
  │                 → data/disease_knowledge.json guidance and citations
  ├─ /chat, /chat/translate, /chat/speech → assistant/localization providers
  ├─ /risk, weather and location services → weather/risk response
  └─ model version, monitoring, drift and registry endpoints
```

## Models and knowledge

The plant identifier is the 14-class PlantVillage CNN contract candidate. The separate unified disease checkpoint is a 32-class contract candidate covering nine plants. In the local demonstration, `AGRIVISION_LOCAL_DISEASE_DEMO=1` permits inference through that candidate without changing its registry status. Production disease routing accepts approved active contracts. Supported plant validation and confidence thresholds can abstain rather than invent a diagnosis. Disease guidance is a separate source-backed catalog; unsupported guidance is reported as unavailable. Model confidence is not field accuracy.

## MLOps path

```text
Versioned datasets/artifacts (DVC) → recorded candidate evaluations (MLflow)
→ versioned candidate contracts → authenticated human approval/activation
→ deployment → production prediction logs → reference drift reports
→ gated retraining plan → new evaluation → explicit human approval
```

DVC uses the configured local remote at `.dvc_storage`. MLflow stores runs in SQLite and local artifacts. `data/model_registry.json` records task, version, approval status, checkpoint digest, taxonomy and evaluation references. Production and local-demo prediction logs are separate. The monitoring reference is built from validation data; synthetic examples are demonstrations and never production observations. The retraining gate currently blocks because no approved active baseline exists. GitHub Actions validates syntax/configuration/tests and smoke endpoints; it does not deploy or train. Docker Compose defines frontend, backend and MLflow services, but requires Docker Engine.

## Weather and locations

The weather page uses its preserved direct Open-Meteo browser request and original city selector; GPS supplies coordinates to that request and the page displays those coordinates. Crop risk is calculated from returned weather values by the existing project rules. Weather requests require network access.

## Chat and speech

The widget is injected on all seven pages by `js/chat.js`. English speech prefers an exact `en-IN` voice and falls back to another English voice (the tested Chrome has `en-US`); Hindi requires `hi-IN`. No cross-language voice substitution occurs. Replies in Hindi and Marathi need the configured Translation API for natural translated backend content; without it, the service returns a localized unavailable message. Cloud speech fallback needs the Google TTS key and enabled API. Voice input uses browser SpeechRecognition and microphone permission. See `PROJECT_RUN_GUIDE.md` for configuration and local commands.
