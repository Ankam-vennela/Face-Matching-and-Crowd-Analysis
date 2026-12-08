# Backend: Face Matching & Crowd Analysis API

FastAPI service that compares a **reference face** against a **crowd image or video**. It detects every face, scores each one against the reference with **InsightFace embeddings and cosine similarity**, and returns an annotated image or video with the results.

This folder contains the API only. The web interface lives in [`../Frontend`](../Frontend).

**Live API:** https://theif-detection-2.onrender.com
**Health check:** `/health` · **Interactive docs:** `/docs`

> The API is hosted on a free-tier-style service, so the first request after a period of inactivity may take longer while the server wakes up and loads the model.

---

## Overview

| | |
|---|---|
| Framework | FastAPI + Uvicorn |
| Face model | InsightFace `buffalo_sc` (detection + recognition), CPU inference via ONNX Runtime |
| Similarity | Cosine similarity between face embeddings |
| Image / video processing | OpenCV, NumPy |
| Supported images | `.jpg`, `.jpeg`, `.png` |
| Supported videos | `.mp4`, `.avi`, `.mov`, `.mkv`, `.webm` |

The lightweight `buffalo_sc` model and CPU-only inference keep memory usage low enough for small hosting plans.

---

## Backend Structure

```
Backend/
├── app.py              # FastAPI app: CORS, routes, validation, image pipeline
├── face_model.py       # Loads the InsightFace model (CPU, 320x320 detection size)
├── face_utils.py       # Largest-face selection + cosine similarity
├── video_detector.py   # Frame-by-frame video analysis and annotation
└── requirements.txt    # Python dependencies
```

Uploaded files and generated results are written to `uploads/` and `output/` next to `app.py`. Both folders are created automatically on startup and are git-ignored.

---

## Run Locally

```bash
cd Backend

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt

uvicorn app:app --reload
```

- API: http://127.0.0.1:8000
- Docs: http://127.0.0.1:8000/docs

The InsightFace model is downloaded automatically on the first start, so the first launch takes longer and needs an internet connection. Python 3.10 or 3.11 is recommended.

---

## API Endpoints

### `GET /` and `GET /health`

Confirm the service is running.

```json
{ "status": "healthy", "model": "InsightFace" }
```

### `POST /analyze`

Compare a reference face against a crowd image or video.

**Request:** `multipart/form-data`

| Field | Type | Description |
|---|---|---|
| `reference` | file | Reference face image (`.jpg`, `.jpeg`, `.png`) |
| `crowd_media` | file | Crowd image or video |

```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -F "reference=@reference.jpg" \
  -F "crowd_media=@crowd.jpg"
```

**Image response**

```json
{
  "message": "Image analysis completed",
  "media_type": "image",
  "faces_detected": 12,
  "best_similarity": 0.6123,
  "similarity_percentage": 61.23,
  "result_image": "/output/<id>_result.jpg"
}
```

**Video response** has the same fields, with `"media_type": "video"` and `"result_video": "/output/<id>_result.mp4"`. For videos, `faces_detected` counts faces across all analyzed frames, not unique people.

**Errors** return HTTP `400` with a message, including:

- missing reference image or crowd media
- unsupported file type
- unreadable image or video
- no face detected in the reference image, crowd image, or video

### `GET /output/{filename}`

Serves the annotated image or video produced by `/analyze`.

---

## How the Analysis Works

1. The reference image is saved under a unique ID and read with OpenCV.
2. InsightFace detects faces in it, and the **largest face** becomes the target embedding.
3. **Images:** every detected face gets a cosine-similarity score and an annotated box.
4. **Videos:** every 5th frame is analyzed. Detections are reused for the frames in between, and the annotated video is re-encoded as MP4.
5. Boxes are **green** at or above the 0.45 similarity threshold and **red** below it. The response reports the best score found.

---

## Configuration

| Setting | Where | Default |
|---|---|---|
| Match threshold (box color) | `app.py`, `video_detector.py` | `0.45` |
| Video frame skip | `process_video(..., frame_skip=5)` | `5` |
| Detection size | `face_model.py` (`det_size`) | `(320, 320)` |
| Allowed CORS origins | `app.py` (`allow_origins`) | `localhost:5500`, `127.0.0.1:5500`, plus your deployed frontend |

When you deploy the frontend, add its exact URL (scheme and domain, no spaces or trailing path) to `allow_origins`, or browser requests to `/analyze` will be blocked.

---

## Deploying to Render

| Setting | Value |
|---|---|
| Root directory | `Backend` |
| Build command | `pip install -r requirements.txt` |
| Start command | `uvicorn app:app --host 0.0.0.0 --port $PORT` |

Files saved to `uploads/` and `output/` live on the server's local disk, which is not permanent on most hosting platforms. Annotated results can disappear after a restart or redeploy.

---

## Notes

- Results are similarity estimates, not proof of identity. Use this project for learning and demonstration only, with images you have the right to use.
- Large videos take longer on CPU-only hosting.
