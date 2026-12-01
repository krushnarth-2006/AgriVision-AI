# 🌱 AgriVision AI

## AI-Powered Crop Disease Detection & Smart Farming Assistant

**Current model status:** no model is currently marked AI-approved. Catalogue membership does not imply model support.

<p align="center">
  <b>Empowering Indian Farmers with Artificial Intelligence 🌱🤖</b>
</p>

<p align="center">
An AI-powered platform that enables early crop disease detection, intelligent treatment recommendations, and smarter farming decisions using Computer Vision and Vision Transformer (ViT) technology.
</p>

---

## 🌐 Live Demo


### 🚀 Web Application

🔗 https://agri-vision-1--vanshmanitiwari.replit.app/

### 🎥 Demo Video

🔗 https://drive.google.com/file/d/1dgNmYjxSnha0Zo76NaNwkoqqPVAW6U6e/view?usp=sharing

---

# 🚀 Overview

**AgriVision AI** is an AI-powered smart agriculture platform designed to help farmers detect crop diseases at an early stage using Artificial Intelligence and Computer Vision.

The platform enables farmers to upload crop leaf images, analyze plant health using a Vision Transformer (ViT) model, identify possible diseases, generate confidence-based predictions, and receive treatment recommendations. By making advanced AI technology simple and accessible, AgriVision AI supports faster decision-making, reduces crop losses, and promotes smarter farming practices across India.

---

# 🎯 Problem Statement

Agriculture is one of the strongest pillars of India's economy and supports the livelihood of millions of farming families. However, crop diseases are often detected only after significant damage has occurred due to limited access to agricultural experts, lack of timely diagnosis, and dependence on manual inspection.

Late disease detection leads to reduced productivity, increased farming costs, and financial losses. Farmers need an affordable, intelligent, and accessible solution that provides instant crop health analysis and actionable recommendations.

---

# 💡 Our Solution

AgriVision AI combines Artificial Intelligence and Computer Vision to provide instant crop disease detection.

Using a simple smartphone interface, farmers can:

* 📷 Upload a crop leaf image
* 🤖 Receive AI-powered disease detection
* 📊 View confidence-based predictions
* 🌿 Get treatment recommendations
* 🌦 Make informed farming decisions

The platform transforms complex AI into a practical solution that farmers can use easily without requiring technical expertise.

---

# ✨ Key Features

## 🤖 AI Crop Disease Detection

* Vision Transformer (ViT) based disease classification
* Instant crop health analysis
* Confidence score for every prediction
* Supports multiple crop categories

### 🌿 Smart Treatment Recommendations

* AI-assisted treatment suggestions
* Preventive farming guidance
* Better crop management support

### 📊 Farmer Dashboard

* Crop health monitoring
* Farming insights
* User-friendly interface
* Smart agricultural experience

### ⚡ Fast & Accessible

* Responsive web application
* Easy image upload
* Fast AI predictions
* Designed for practical field usage

---

# 🧠 Artificial Intelligence Model

AgriVision AI keeps a 17-plant catalogue and a hybrid model-routing architecture. Disease prediction is available only for an approved specialist model; no model is currently marked AI-approved.

| Component    | Details                             |
| ------------ | ----------------------------------- |
| Model        | wambugu71/crop_leaf_diseases_vit    |
| Architecture | Vision Transformer (ViT)            |
| Framework    | Hugging Face Transformers + PyTorch |
| Task         | Legacy checkpoint reference; mapping unverified |

### Active Plant Catalogue (17)

* Apple
* Maize (Corn)
* Soybean
* Potato
* Tomato
* Grapes
* Citrus
* Wheat
* Sorghum
* Groundnut
* Blueberry
* Cherry
* Peach
* Bell Pepper
* Raspberry
* Squash
* Strawberry

Catalogue membership is not a claim of AI support. The strict router requires an approved model and validated checkpoint for a plant.

---

# ⚙️ How It Works

```text
Crop Leaf Image
        │
        ▼
Web Application
        │
        ▼
FastAPI Backend
        │
        ▼
Vision Transformer (ViT)
        │
        ▼
Disease Prediction
        │
        ▼
Confidence Score
        │
        ▼
Treatment Recommendation
```

---

# 🛠 Technology Stack

## Frontend

* HTML5
* CSS3
* JavaScript

## Backend

* Python
* FastAPI
* Uvicorn

## AI / Machine Learning

* Vision Transformer (ViT)
* Hugging Face Transformers
* PyTorch
* Pillow
* Torchvision

## Development & Deployment

* GitHub
* Replit

---

# 🌱 Innovation

AgriVision AI combines Artificial Intelligence with agriculture to address one of India's most important challenges—early crop disease detection.

The platform delivers AI-powered diagnosis, treatment recommendations, and a farmer-friendly interface, making advanced technology accessible to rural communities and supporting smarter agricultural practices.

---

# 🇮🇳 Impact for India

India is home to one of the world's largest farming communities, making agriculture essential to the nation's economy and food security.

AgriVision AI aims to:

* 🌱 Enable early crop disease detection
* 📉 Reduce crop losses
* 🤖 Make AI accessible for farmers
* 📈 Improve agricultural productivity
* 🚜 Support digital transformation in Indian agriculture

---

# 🔮 Future Roadmap

Future enhancements include:

* 📱 Mobile application
* 🌍 Regional language support
* 🎙 Voice-based farming assistant
* 🌦 Weather-based disease alerts
* 📈 AI-powered crop yield prediction
* 🛰 IoT and satellite integration
* 🤖 Personalized farming recommendations

---

# 🤝 Partner Ecosystem

AgriVision AI is developed as part of the **Build in AI for India Hackathon** ecosystem.

The project is designed to support future integration with AI services, voice technologies, automation platforms, and agriculture data systems to enhance scalability and farmer experience.

---

# 👥 Contributors

| Name         | GitHub                              |
| ------------ | ----------------------------------- |
| Bhoomi Jain | https://github.com/bhoomijn         |
| Sansu Kumar  | https://github.com/sansukumar57-dev |
| Vansh  | https://github.com/1vansh-5 |

**Team:** AI4India Innovators

---

# ⭐ Conclusion

AgriVision AI demonstrates how Artificial Intelligence can make crop disease detection faster, smarter, and more accessible.

By combining Computer Vision, Vision Transformer technology, and a farmer-centric design, the platform empowers farmers to make informed decisions, improve crop health, and move towards a more sustainable future for Indian agriculture.

---

## 🌱 Built with ❤️ for Indian Farmers


## What's new in v2

| Area | Upgrade |
| --- | --- |
| AI result | Top-3 predictions, crop name, **severity** (None/Low/Moderate/High), low-confidence warning, symptoms, chemical + organic treatment, prevention |
| Languages | One-tap **English / Hindi** advice (delivers the "regional language" roadmap item) |
| Reports | **Save report as PDF** from any result (print stylesheet) |
| Weather | Live 7-day forecast (Open-Meteo), city picker + GPS, irrigation advice |
| Disease risk | **Weather-based disease alerts** (Low/Moderate/High) from `data/risk_rules.json` |
| Dashboard | Health score, disease frequency chart, alerts, and editable farm profile, all computed from real scans (fake numbers removed) |
| Backend | Input validation, `/health`, `/risk`, `/diseases`, top-k, lazy model load, **demo mode**, logging, inference time |
| Quality | 10 automated tests (pytest), fixed CI pipeline, flake8 clean |

## Run it

For the current Candidate-2 + unified disease local demo and MLOps walkthrough, follow [PROJECT_RUN_GUIDE.md](PROJECT_RUN_GUIDE.md). The older commands below describe the legacy demo only.

```bash
pip install -r backend/requirements.txt
python -m uvicorn app:app --app-dir backend --port 8000        # real ViT model (downloads on first run)
AGRIVISION_DEMO=1 python -m uvicorn app:app --app-dir backend  # demo mode: no model download, for presentations
python -m http.server 5500                                      # frontend -> http://127.0.0.1:5500
pytest -q                                                       # tests
```

On Windows PowerShell set demo mode with `$env:AGRIVISION_DEMO="1"` before starting uvicorn.

### API

| Endpoint | Purpose |
| --- | --- |
| `POST /predict` | Image to disease, severity, top-3, advice (EN + HI) |
| `GET /risk?temp=&humidity=&rain=` | Disease risk from weather |
| `GET /diseases` | Knowledge base |
| `GET /health` | Model status |

### Honest limitations
Market prices in `data/market.json` are sample values (clearly labelled in the UI). The active plant catalogue contains exactly 17 plants. The legacy model registry entry includes Rice, remains a candidate with unverified class mapping, and requires revalidation; it is not an approved specialist for routing.

---

## Interactive features (v1)

- Drag-and-drop leaf image upload with file type and size checks.
- Backend connection status and clearer prediction errors.
- AI predictions with confidence and treatment guidance.
- Scan history saved locally in the current browser (up to 30 entries).
- Optional location-based current weather through Open-Meteo; location access is requested only when selected.
- Responsive layouts for desktop and mobile.

