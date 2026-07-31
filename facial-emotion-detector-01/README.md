# Facial Emotion Detector

A full-stack deep-learning mini project that predicts the main facial emotion in an uploaded photo or webcam snapshot. The frontend is built with React; the API is FastAPI. It uses a pretrained vision transformer fine-tuned for facial-expression recognition, so it can run without training a CNN from scratch.

> Educational project only. Facial-expression predictions can be wrong and must not be used to make decisions about a person's mental health, identity, character, or opportunities.

## Features

- Upload a JPG, PNG, or WEBP image
- Take a webcam photo directly in the browser
- Predict the most likely emotion and show confidence scores
- Responsive React interface with plain CSS
- FastAPI endpoint with input validation

## Project structure

```text
facial-emotion-detector/
├── backend/             # FastAPI and Hugging Face image-classification model
├── frontend/            # React + Vite interface
├── .gitignore
└── README.md
```

## Run locally

### 1. Start the backend

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

The first prediction downloads the model files (internet connection required) and can take a little longer.

### 2. Start the frontend

Open a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open the local URL Vite prints, normally `http://localhost:5173`.

## API

`POST /predict`

- Form field: `file` — image file (`.jpg`, `.jpeg`, `.png`, `.webp`)
- Response: best prediction and the top emotion scores

`GET /health` checks whether the API is running.

## Ideas to extend it

- Train a CNN yourself using the FER2013 dataset and compare it with the pretrained model.
- Add prediction history using SQLite.
- Draw a face bounding box with a separate face-detection model.
- Add a model-selection page that compares CNN and vision-transformer outputs.
