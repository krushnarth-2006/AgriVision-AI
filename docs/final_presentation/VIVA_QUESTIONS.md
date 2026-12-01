# AgriVision AI viva questions and answers

1. **What problem does AgriVision AI address?** It helps a user identify a supported crop from a leaf image, route it to disease classification, show curated disease guidance, and view location-based weather risk.
2. **What are the main application layers?** Static browser pages, a FastAPI backend, model and knowledge modules, and data/MLOps artifacts.
3. **How does an image reach the backend?** The browser submits it as multipart form data to `/route-predict`; the backend validates the upload before inference.
4. **Why identify the plant before disease classification?** The plant model narrows routing to crops supported by a disease model and helps reject unsupported plants.
5. **What happens for an unsupported or uncertain plant?** The router abstains or returns a clear unavailable diagnosis rather than inventing disease details.
6. **What does confidence mean?** It is the model's score for a prediction, not its probability of being correct in the field and not overall accuracy.
7. **What is a healthy prediction?** The disease classifier selects a healthy class for a supported plant; it is still a model result and should be checked against field conditions.
8. **Where do disease explanations come from?** A separate disease knowledge catalog keyed by taxonomy identifiers, with source references and explicit unavailable fields where evidence is missing.
9. **Does the model generate agricultural treatment instructions?** The model predicts a class; treatment guidance is separate, curated and source-backed.
10. **What is the plant model's reported test accuracy?** 99.5578% on its held-out PlantVillage set; this is not real-world field accuracy.
11. **What is its reported macro F1?** 99.4811% on that held-out set.
12. **What are the disease model's reported metrics?** 98.6713% accuracy and 98.2281% macro F1 on the reported held-out set.
13. **Why use macro F1?** It averages class-level F1 scores equally and reveals minority-class performance better than accuracy alone.
14. **What is DVC used for here?** Tracking/versioning datasets, model artifacts, metrics, pipeline dependencies and reproducibility metadata.
15. **What DVC remote is configured?** A local remote at `../.dvc_storage`; it is not an offsite backup.
16. **Is bare `dvc repro` safe?** Yes. The current pipeline has validation, selected-candidate integrity, validation-only drift reference, and retraining safety-plan stages; it contains no training stage.
17. **What does MLflow store?** Existing candidate experiment runs with parameters, metrics and artifacts, using SQLite tracking and local artifacts.
18. **What is the model registry's role?** It binds model versions to task, taxonomy, checkpoint digest, evaluation and lifecycle approval status.
19. **What is a candidate model?** A version awaiting validation/approval; candidate inference is restricted to local demonstration mode.
20. **How is model integrity checked?** The checkpoint's SHA-256 is recomputed and compared with registry metadata.
21. **Can startup promote a model?** No. Approval and activation require an authenticated registry operator and explicit lifecycle calls.
22. **Why separate demo from production monitoring?** Demo predictions are examples and must not contaminate genuine production statistics or drift measurements.
23. **What is data drift?** A change in observed input or prediction distributions compared with a reference; by itself it does not prove model accuracy declined.
24. **What is the drift reference?** A deterministic validation-derived reference; production drift waits for an active model and enough production observations.
25. **Why is retraining blocked?** There is no approved active production baseline to compare against.
26. **Does the retraining plan train a model?** No. The workflow reports eligibility and the current result is `blocked_no_active_baseline`.
27. **How is retraining kept safe?** It requires eligible labeled data, baseline comparisons, thresholds and human registry approval; it does not activate automatically.
28. **What does GitHub Actions check?** Syntax, configuration, tests, API smoke behavior, available artifact integrity and source/dependency security checks.
29. **Was remote CI run for this delivery?** No remote execution was available/authorized; local validation is not a GitHub Actions result.
30. **What services does Compose define?** Frontend, FastAPI backend and MLflow UI, with persistent named volumes and health checks.
31. **Were Docker containers verified?** No. Docker Engine was unavailable, so only repository configuration and workflow validation can be reported.
32. **How does GPS work on the preserved weather page?** The browser supplies coordinates after permission, uses them for the Open-Meteo request, and displays those coordinates as the current location.
33. **How are Maharashtra locations searched?** A bundled GeoNames populated-place/admin index supports local prefix search and selection.
34. **What drives the forecast?** The original city selector or GPS coordinates are sent directly from the browser to Open-Meteo.
35. **How is disease risk calculated?** Existing project rules evaluate weather inputs; it is a rule-based risk indicator, not a disease diagnosis.
36. **Are crop prices live?** The chatbot action currently gives sample demonstration prices, not live mandi prices.
37. **What are the chatbot languages?** English, Marathi and Hindi, with four quick actions shared across the languages.
38. **How is English speech selected?** It prefers `en-IN` and falls back only to another English browser voice, aligning utterance locale to that voice.
39. **How is Hindi speech protected from wrong-language output?** It requires a genuine `hi-IN` voice or Hindi Cloud TTS fallback; English is never substituted.
40. **What is needed for Hindi/Marathi backend translations?** A backend-only Google Cloud Translation API key, enabled API and billing; without it a localized unavailable message is returned.
41. **What is needed for cloud speech fallback?** A backend-only Google Cloud TTS key, enabled API and billing; the browser uses a local language-matching voice when available.
42. **Why may the microphone not work?** It requires browser SpeechRecognition support, microphone permission, a secure/local origin and any browser recognition service/network it depends on.
43. **What image checks are applied?** Upload type/size and image decoding validation occur before inference; raw image bytes are not part of monitoring events.
44. **Are keys placed in JavaScript?** No; provider keys belong in backend environment variables and `.env` is excluded from Git.
45. **What is the biggest limitation of PlantVillage metrics?** The images are controlled datasets and may not represent field lighting, devices, cultivars or disease mixtures.
46. **What has been verified with live inference?** Local-demo requests classified one potato healthy sample and one potato late blight sample, including plant/disease confidence and source-backed late blight guidance.
47. **What does `disease_diagnosis_available: false` mean in `/ready`?** No disease model is approved active; the local candidate demo flag is a separate opt-in path.
48. **Why doesn't a local pass prove production readiness?** It does not verify public hosting, real farm performance, external services, remote CI, physical audio hardware or production traffic.
49. **How do you reproduce the reported verification?** Use the commands in `PROJECT_RUN_GUIDE.md`, inspect DVC metrics, run the model verification script and use the local API demo with existing checkpoints.
50. **What is the human safety role?** A grower or local agricultural expert confirms model suggestions and makes treatment decisions using local evidence and current product labels.

## MLOps verification questions

**Q: Did you deploy the project in Docker?**  
A: I built and ran the local Docker Compose stack and verified browser-to-backend inference, healthy services, service DNS, persistent volumes and restart behavior. This was not a public deployment.

**Q: Is drift currently happening in production?**  
A: There is no active model and no production prediction window, so production drift is unavailable. Controlled PSI tests use test data, not production evidence.

**Q: How would you detect concept drift?**  
A: Join predictions to verified labels, calculate performance over time windows, and compare with a baseline. Input/prediction distribution changes alone cannot establish concept drift.

**Q: Did the security audit find anything?**  
A: Pinned CI/runtime requirements had no known vulnerabilities. The local DVC environment pins vulnerable `diskcache==5.6.3`; the configured package index did not expose fixed 5.6.4, so it remains an open development dependency issue. CPU Torch/Torchvision wheels could not be audited through PyPI.
