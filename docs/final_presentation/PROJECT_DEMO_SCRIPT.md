# College demo script (12 minutes)

Before presenting, activate `.venv314`, start the backend and static server using `PROJECT_RUN_GUIDE.md`, and confirm `http://127.0.0.1:8000/ready` returns ready. Use a clean leaf image from the available PlantVillage sample set. Keep internet available for geocoding/weather. Explain that these are candidate models and not field-validated diagnoses.

| Time | Demonstration |
|---|---|
| 0:00–1:00 | Introduce AgriVision AI: plant recognition, disease routing, source-backed knowledge, weather, chatbot and MLOps controls. |
| 1:00–2:00 | Show `ai.html`, explain upload validation and the plant → supported crop → disease routing pipeline. |
| 2:00–4:00 | Upload a sample leaf. Point to plant, confidence, healthy/diseased class, disease confidence, symptoms, causes, prevention, management and references. Explain abstention and candidate/demo status. |
| 4:00–5:00 | Show a healthy sample or explain healthy classification. Confidence is a model score, not accuracy. |
| 5:00–6:00 | Open Krishi Saathi. Show exactly English, Marathi and Hindi and the four actions. Test English voice and Hindi voice on the presentation device; if provider credentials are absent, show the text/error honestly. |
| 6:00–7:00 | Demonstrate Marathi text support and explain that Cloud Translation configuration is needed for translated model answers. Do not claim unavailable audio. |
| 7:00–8:30 | Show GPS permission or search Baramati/Kolhapur, select a result, display coordinates/location and load forecast/risk. Explain that selected coordinates drive the forecast. |
| 8:30–9:15 | Show crop-price action as sample demonstration prices, not live mandi quotes. |
| 9:15–10:00 | Show DVC metrics and MLflow candidate runs, then model registry candidate status and checkpoint verification. |
| 10:00–11:00 | Show local-demo monitoring separated from production and drift status waiting for an active model. |
| 11:00–12:00 | Show retraining safety plan blocked without an approved active baseline; summarize CI and Compose status, including any unavailable external runner/Engine. |

Close with the distinction between an implemented workflow, a verified local check, and a production capability. Do not claim live crop prices, production accuracy, active-model drift, automatic retraining, remote CI, or Docker deployment unless freshly verified.

## Ordered MLOps evidence sequence

1. **Docker configuration:** run `docker compose config --quiet`, then `docker compose ps`; show `Dockerfile`, `Dockerfile.frontend`, `docker-compose.yml`, and Nginx config. Local image build, service health, browser frontend, backend inference, and restart behavior have been verified. Describe this as a local Compose deployment, not a public deployment.
2. **CI/CD:** open `.github/workflows/ci.yml`; show Python compile/tests, Node syntax/tests, YAML/Compose checks, checkpoint integrity, and security audit steps. A local pass is not a GitHub Actions run.
3. **Security:** show `.gitignore`, `.dockerignore`, and `.env.example` without exposing secret values. Disclose the unresolved `diskcache==5.6.3` dev dependency advisory; do not claim a fully clean dependency audit.
4. **Local monitoring:** upload a demo leaf and open `/model/monitoring/local-demo`. Identify model versions, prediction class, confidence, latency, and `production_data=false`.
5. **Drift and safety:** open `/model/monitoring/drift` and explain that no active model means no production drift window. Show `mlops/retraining/retraining_plan.json` reporting `blocked_no_active_baseline`. Label PSI fixtures as controlled tests; concept drift needs verified labels and performance tracking.
