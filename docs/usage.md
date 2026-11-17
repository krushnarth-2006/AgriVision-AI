# Run AgriVision AI locally (Windows PowerShell)

The project has a static HTML frontend and a FastAPI backend. Use Python 3.12 for the PyTorch and Transformers dependencies.

## 1. Install backend dependencies

From the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r backend\requirements.txt
```

## 2. Start the backend

In the activated environment, from the repository root:

```powershell
python -m uvicorn app:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

The first startup downloads the Hugging Face model and needs an internet connection. Check the API at <http://127.0.0.1:8000/>.

## 3. Start the frontend

Open a second PowerShell window at the repository root and run:

```powershell
py -3.12 -m http.server 5500 --bind 127.0.0.1
```

Open <http://127.0.0.1:5500/>. The disease detection page is <http://127.0.0.1:5500/ai.html>.

Stop either server with Ctrl+C. The frontend sends image predictions to the local backend at `http://127.0.0.1:8000`.
