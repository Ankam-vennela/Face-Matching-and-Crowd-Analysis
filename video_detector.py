import cv2
from face_utils import cosine_similarity


def process_video(
    model,
    suspect_embedding,
    input_path,
    output_path,
    frame_skip=5
):
    cap = cv2.VideoCapture(input_path)

    if not cap.isOpened():
        raise ValueError("Could not open uploaded video.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 25

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise ValueError("Could not create output video.")

    best_similarity = -1.0
    faces_detected = 0
    frame_number = 0
    last_detections = []

    while True:

        success, frame = cap.read()

        if not success:
            break

        frame_number += 1

        if frame_number % frame_skip == 0:

            faces = model.get(frame)

            last_detections = []

            for face in faces:

                similarity = cosine_similarity(
                    suspect_embedding,
                    face.embedding
                )

                faces_detected += 1

                best_similarity = max(
                    best_similarity,
                    similarity
                )

                x1, y1, x2, y2 = map(
                    int, face.bbox
                )

                last_detections.append(
                    (x1, y1, x2, y2, similarity)
                )

        for x1, y1, x2, y2, similarity in last_detections:

            color = (
                (0, 255, 0)
                if similarity >= 0.45
                else (0, 0, 255)
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            label = f"Similarity: {similarity * 100:.2f}%"

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        writer.write(frame)

    cap.release()
    writer.release()

    return best_similarity, faces_detected