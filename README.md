# Face Matching & Crowd Analysis

A web application that takes a **reference face** and a **crowd image or video**, finds every face in the crowd, and scores how similar each one is to the reference. Results are returned as an annotated image or video with bounding boxes and similarity percentages.

Built with **FastAPI**, **InsightFace** (ArcFace-based face embeddings), **OpenCV**, and a lightweight HTML/CSS/JavaScript frontend.

---

## Features

- **Face detection in dense scenes**: detects all faces in a crowd photo or video frame.
- **Embedding-based matching**: converts each face into a numeric embedding and ranks it against the reference using **cosine similarity**.
- **Image and video support**: images (`.jpg`, `.jpeg`, `.png`) and videos (`.mp4`, `.avi`, `.mov`, `.mkv`, `.webm`).
- **Visual annotation**: draws a bounding box and similarity score on every detected face. Boxes are **green** when similarity is at or above the threshold (0.45) and **red** below it.
- **Efficient video processing**: analyzes every 5th frame and reuses the latest detections for the frames in between.
- **Summary metrics**: returns the number of faces detected and the best similarity score found.
- **Input validation**: rejects unsupported file types, unreadable files, and uploads with no detectable face, with clear error messages.
- **REST API with auto-generated docs**: interactive Swagger UI at `/docs`.

---

## How It Works

```
Reference image ──► detect faces ──► pick largest face ──► reference embedding ─┐
                                                                                 ├─► cosine similarity ─► annotate ─► result
Crowd image/video ─► detect faces (every face / every 5th video frame) ─► embeddings ┘
```

1. The reference image is uploaded and the **largest face** in it is used as the target.
2. Faces in the crowd image (or sampled video frames) are detected and converted to embeddings by InsightFace's `buffalo_sc` model.
3. Each crowd face is compared to the reference using cosine similarity.
4. OpenCV draws a box and score on each face, and the annotated image or video is saved and served back.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend / API | Python, FastAPI, Uvicorn |
| Face detection & recognition | InsightFace (`buffalo_sc`), ONNX Runtime (CPU) |
| Image & video processing | OpenCV, NumPy, Pillow |
| Frontend | HTML, CSS, JavaScript |

---

## Project Structure

```
.
├── app.py              # FastAPI app: routes, validation, image pipeline
├── face_model.py       # Loads the InsightFace model (CPU)
├── face_utils.py       # Embedding extraction + cosine similarity
├── video_detector.py   # Frame-by-frame video analysis and annotation
├── requirements.txt
├── Frontend/
│   ├── index.html      # Upload page
│   ├── result.html     # Results page
│   └── static/         # style.css, script.js, result.js
├── lessons/            # Early experiments (detect, recognize, compare, draw)
├── uploads/            # Saved uploads (git-ignored)
└── output/             # Annotated results served at /output (git-ignored)
```

---

## Getting Started

### Prerequisites

- Python 3.10 or 3.11 (recommended)
- `pip`

### 1. Clone and install

```bash
git clone https://github.com/Ankam-vennela/Theif_Detection.git
cd Theif_Detection

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

> The InsightFace `buffalo_sc` model is downloaded automatically the first time the server starts.

### 2. Run the backend

```bash
uvicorn app:app --reload
```

The API runs at `http://127.0.0.1:8000`. Open `http://127.0.0.1:8000/docs` for the interactive API docs.

### 3. Run the frontend

The frontend is a static site that calls the API.

1. In `Frontend/static/script.js` and `Frontend/static/result.js`, set:
   ```js
   const API_BASE_URL = "http://127.0.0.1:8000";
   ```
2. Serve the `Frontend` folder on port **5500** (for example, the VS Code **Live Server** extension), which matches the allowed CORS origins in `app.py`.
3. Open `http://127.0.0.1:5500`, upload a reference face and a crowd image or video, and click analyze.

---

## API Reference

### `GET /` and `GET /health`

Health checks.

```json
{ "status": "healthy", "model": "InsightFace" }
```

### `POST /analyze`

Compares a reference face against a crowd image or video.

**Request**: `multipart/form-data`

| Field | Type | Description |
|---|---|---|
| `reference` | file | Reference face image (`.jpg`, `.jpeg`, `.png`) |
| `crowd_media` | file | Crowd image or video |

**Example**

```bash
curl -X POST http://127.0.0.1:8000/analyze \
  -F "reference=@reference.jpg" \
  -F "crowd_media=@crowd.jpg"
```

**Response (image)**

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

**Response (video)** returns the same fields with `"media_type": "video"` and a `result_video` path (`/output/<id>_result.mp4`).

**Errors** are returned as HTTP `400` with a message, for example: no face detected in the reference image, unsupported media format, or unreadable file.

Annotated files are served from `GET /output/<filename>`.

---

## Configuration

| Setting | Location | Default | Purpose |
|---|---|---|---|
| Match threshold | `app.py`, `video_detector.py` | `0.45` | Boxes at or above this similarity are drawn green |
| Frame skip | `process_video(..., frame_skip=5)` | `5` | Analyze every Nth video frame |
| Detection size | `face_model.py` (`det_size`) | `(320, 320)` | Trade-off between speed and small-face detection |
| Allowed origins | `app.py` (CORS) | localhost:5500 | Add your deployed frontend URL here |

---

## Limitations

- Runs on **CPU only**, so large videos can take a while to process.
- Uses the lightweight `buffalo_sc` model, which favors speed over maximum accuracy on very small, blurred, or heavily occluded faces.
- Only the **largest face** in the reference image is used as the target.
- The similarity score is a statistical estimate, not proof of identity. The 0.45 threshold is a tunable heuristic.

## Responsible Use

This project is for **learning and demonstration**. Face recognition can be wrong and can be misused. Only use images you have the right to use, obtain consent where required, and never treat a similarity score as a basis for accusing or identifying a real person.

---

## Roadmap

- [ ] GPU support via ONNX Runtime CUDA
- [ ] Support for multiple reference faces
- [ ] Docker setup and one-command deployment
- [ ] Automatic cleanup of uploaded and generated files
- [ ] Configurable threshold from the UI

---

## Author

**Ankam Vennela**
[GitHub](https://github.com/Ankam-vennela) · [LinkedIn](https://linkedin.com/in/vennela-ankam-544740318)
