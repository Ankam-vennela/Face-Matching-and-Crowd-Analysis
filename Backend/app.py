
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import os
import shutil
import uuid
import cv2

from face_model import load_model
from face_utils import cosine_similarity
from video_detector import process_video


# --------------------------------
# 1. CREATE FASTAPI APPLICATION
# --------------------------------

app = FastAPI(title="Thief Detection API")


# --------------------------------
# 2. CORS CONFIGURATION
# --------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5500",
        "http://127.0.0.1:5500",
        " https://theif-detection-2.onrender.com"
    ],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------
# 3. CREATE BACKEND DIRECTORIES
# --------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
SUSPECT_DIR = os.path.join(UPLOAD_DIR, "suspect")
CROWD_DIR = os.path.join(UPLOAD_DIR, "crowd")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

for folder in [
    SUSPECT_DIR,
    CROWD_DIR,
    OUTPUT_DIR
]:
    os.makedirs(folder, exist_ok=True)


# Serve processed images and videos
app.mount(
    "/output",
    StaticFiles(directory=OUTPUT_DIR),
    name="output"
)


# --------------------------------
# 4. LOAD INSIGHTFACE MODEL
# --------------------------------

print("Loading InsightFace model...")

model = load_model()

print("InsightFace model loaded successfully!")


# --------------------------------
# 5. HEALTH CHECK
# --------------------------------

@app.get("/")
def home():
    return {
        "message": "Thief Detection API is running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "InsightFace"
    }


# --------------------------------
# 6. ANALYZE SUSPECT AND CROWD
# --------------------------------

@app.post("/analyze")
async def analyze(
    reference: UploadFile = File(...),
    crowd_media: UploadFile = File(...)
):

    # Validate uploaded files
    if not reference.filename:
        raise HTTPException(400, "Reference image is missing")

    if not crowd_media.filename:
        raise HTTPException(400, "Crowd media is missing")

    reference_ext = os.path.splitext(reference.filename)[1].lower()
    crowd_ext = os.path.splitext(crowd_media.filename)[1].lower()

    allowed_images = [".jpg", ".jpeg", ".png"]
    allowed_videos = [".mp4", ".avi", ".mov", ".mkv", ".webm"]

    if reference_ext not in allowed_images:
        raise HTTPException(400, "Upload a valid suspect image")

    if crowd_ext not in allowed_images + allowed_videos:
        raise HTTPException(400, "Unsupported crowd media format")

    # Generate unique filenames
    unique_id = uuid.uuid4().hex

    reference_path = os.path.join(
        SUSPECT_DIR,
        unique_id + reference_ext
    )

    crowd_path = os.path.join(
        CROWD_DIR,
        unique_id + crowd_ext
    )

    try:

        # Save suspect image
        with open(reference_path, "wb") as buffer:
            shutil.copyfileobj(reference.file, buffer)

        # Save crowd image/video
        with open(crowd_path, "wb") as buffer:
            shutil.copyfileobj(crowd_media.file, buffer)

        # --------------------------------
        # 7. READ SUSPECT IMAGE
        # --------------------------------

        reference_image = cv2.imread(reference_path)

        if reference_image is None:
            raise HTTPException(
                400,
                "Could not read suspect image"
            )

        reference_faces = model.get(reference_image)

        if len(reference_faces) == 0:
            raise HTTPException(
                400,
                "No face detected in suspect image"
            )

        # Select largest face
        reference_face = max(
            reference_faces,
            key=lambda face: (
                (face.bbox[2] - face.bbox[0]) *
                (face.bbox[3] - face.bbox[1])
            )
        )

        suspect_embedding = reference_face.embedding

        # --------------------------------
        # 8. PROCESS VIDEO
        # --------------------------------

        if crowd_ext in allowed_videos:

            output_path = os.path.join(
                OUTPUT_DIR,
                unique_id + "_result.mp4"
            )

            best_similarity, faces_detected = process_video(
                model,
                suspect_embedding,
                crowd_path,
                output_path
            )

            if faces_detected == 0:
                raise HTTPException(
                    400,
                    "No faces detected in the video"
                )

            return {
                "message": "Video analysis completed",
                "media_type": "video",
                "faces_detected": faces_detected,
                "best_similarity": round(best_similarity, 4),
                "similarity_percentage": round(
                    best_similarity * 100, 2
                ),
                "result_video": (
                    "/output/" + unique_id + "_result.mp4"
                )
            }

        # --------------------------------
        # 9. PROCESS CROWD IMAGE
        # --------------------------------

        crowd_image = cv2.imread(crowd_path)

        if crowd_image is None:
            raise HTTPException(
                400,
                "Could not read crowd image"
            )

        faces = model.get(crowd_image)

        if len(faces) == 0:
            raise HTTPException(
                400,
                "No faces detected in crowd image"
            )

        best_similarity = -1.0

        for index, face in enumerate(faces, start=1):

            similarity = cosine_similarity(
                suspect_embedding,
                face.embedding
            )

            best_similarity = max(
                best_similarity,
                similarity
            )

            x1, y1, x2, y2 = map(
                int, face.bbox
            )

            color = (
                (0, 255, 0)
                if similarity >= 0.45
                else (0, 0, 255)
            )

            cv2.rectangle(
                crowd_image,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            label = (
                f"Face {index}: {similarity * 100:.2f}%"
            )

            cv2.putText(
                crowd_image,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        # --------------------------------
        # 10. SAVE PROCESSED IMAGE
        # --------------------------------

        result_filename = unique_id + "_result.jpg"

        output_path = os.path.join(
            OUTPUT_DIR,
            result_filename
        )

        cv2.imwrite(output_path, crowd_image)

        return {
            "message": "Image analysis completed",
            "media_type": "image",
            "faces_detected": len(faces),
            "best_similarity": round(best_similarity, 4),
            "similarity_percentage": round(
                best_similarity * 100, 2
            ),
            "result_image": "/output/" + result_filename
        }

    finally:
        await reference.close()
        await crowd_media.close()
