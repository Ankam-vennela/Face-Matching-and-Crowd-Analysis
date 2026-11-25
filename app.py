from fastapi import FastAPI, Request, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

import os
import shutil
import cv2
import time

from face_model import load_model
from face_utils import cosine_similarity
from video_detector import process_video

def resize_image(image, max_width=1280):
    height, width = image.shape[:2]

    if width > max_width:
        scale = max_width / width

        new_width = int(width * scale)
        new_height = int(height * scale)

        image = cv2.resize(
            image,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA
        )

    return image

app = FastAPI()

# Create required folders
for folder in [
    "uploads/suspect",
    "uploads/crowd",
    "output"
]:
    os.makedirs(folder, exist_ok=True)

# Connect frontend folders
app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
)

app.mount(
    "/output",
    StaticFiles(directory="output"),
    name="output"
)

templates = Jinja2Templates(directory="templates")

# Load InsightFace model once
model = load_model()

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )

@app.get("/results", response_class=HTMLResponse)
async def results_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="result.html",
        context={}
    )

@app.post("/analyze")
async def analyze(
    reference: UploadFile = File(...),
    crowd_media: UploadFile = File(...)
):
    # Save uploaded reference image
    reference_path = os.path.join(
        "uploads/suspect",
        reference.filename
    )

    with open(reference_path, "wb") as buffer:
        shutil.copyfileobj(reference.file, buffer)

    # Save uploaded crowd image or video
    crowd_path = os.path.join(
        "uploads/crowd",
        crowd_media.filename
    )

    with open(crowd_path, "wb") as buffer:
        shutil.copyfileobj(crowd_media.file, buffer)

    # Read reference image
    reference_image = cv2.imread(reference_path)

    if reference_image is None:
        return {
            "error": "Could not read reference image."
        }

    # Extract reference face embedding
    reference_faces = model.get(reference_image)

    if len(reference_faces) == 0:
        return {
            "error": "No face detected in reference image."
        }

    # Select the largest reference face
    reference_face = max(
        reference_faces,
        key=lambda face: (
            face.bbox[2] - face.bbox[0]
        ) * (
            face.bbox[3] - face.bbox[1]
        )
    )

    suspect_embedding = reference_face.embedding

    extension = os.path.splitext(
        crowd_media.filename
    )[1].lower()

    video_extensions = [
        ".mp4", ".avi", ".mov",
        ".mkv", ".webm"
    ]

    # Process video
    if extension in video_extensions:

        output_path = "output/result.mp4"

        try:
            best_similarity, faces_detected = process_video(
                model,
                suspect_embedding,
                crowd_path,
                output_path
            )
        except ValueError as error:
            return {"error": str(error)}

        if faces_detected == 0:
            return {
                "error": "No faces detected in the video."
            }

        return {
            "message": "Video analysis completed",
            "media_type": "video",
            "faces_detected": faces_detected,
            "best_similarity": round(best_similarity, 4),
            "similarity_percentage": round(
                best_similarity * 100, 2
            ),
            "result_video": "/output/result.mp4"
        }

    # Process crowd image
    crowd_image = cv2.imread(crowd_path)

    if crowd_image is None:
        return {
            "error": "Could not read crowd image."
        }

    faces = model.get(crowd_image)

    if len(faces) == 0:
        return {
            "error": "No faces detected in crowd image."
        }
    best_similarity = -1.0

    for index, face in enumerate(faces, start=1):

        similarity = cosine_similarity(
            suspect_embedding,
            face.embedding
        )

        if similarity > best_similarity:
            best_similarity = similarity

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

        label = f"Face {index}: {similarity * 100:.2f}%"

        cv2.putText(
            crowd_image,
            label,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2
        )

    output_path = "output/result.jpg"

    cv2.imwrite(output_path, crowd_image)

    return {
        "message": "Image analysis completed",
        "media_type": "image",
        "faces_detected": len(faces),
        "best_similarity": round(best_similarity, 4),
        "similarity_percentage": round(
            best_similarity * 100, 2
        ),
        "result_image": "/output/result.jpg"
    }