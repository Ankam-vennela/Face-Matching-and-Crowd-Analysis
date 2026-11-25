import cv2
import numpy as np
from insightface.app import FaceAnalysis

# Load the model
app = FaceAnalysis()
app.prepare(ctx_id=-1)

# Load images
suspect = cv2.imread("images/suspect.jpg")
crowd = cv2.imread("images/crowd.jpg")

# Detect faces
suspect_faces = app.get(suspect)
crowd_faces = app.get(crowd)

# Check suspect image
if len(suspect_faces) == 0:
    print("❌ No face found in suspect image.")
    exit()

# Get suspect embedding
suspect_embedding = suspect_faces[0].embedding

print("Comparing suspect with crowd...\n")

# Compare with each face
threshold = 0.60

best_similarity = -1
best_face = None

for face in crowd_faces:

    crowd_embedding = face.embedding

    similarity = np.dot(suspect_embedding, crowd_embedding) / (
        np.linalg.norm(suspect_embedding)
        * np.linalg.norm(crowd_embedding)
    )

    if similarity > best_similarity:
        best_similarity = similarity
        best_face = face

    x1, y1, x2, y2 = face.bbox.astype(int)

    if similarity >= threshold:
        color = (0,255,0)
    else:
        color = (0,0,255)

    cv2.rectangle(
        crowd,
        (x1,y1),
        (x2,y2),
        color,
        2
    )

    text = f"{similarity*100:.1f}%"

    cv2.putText(
        crowd,
        text,
        (x1, y1-10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2
    )

if best_face is not None:

    x1,y1,x2,y2 = best_face.bbox.astype(int)

    cv2.rectangle(
        crowd,
        (x1,y1),
        (x2,y2),
        (255,0,0),
        4
    )

    print(f"Best Match: {best_similarity*100:.2f}%")

    cv2.imshow("Result", crowd)
cv2.waitKey(0)
cv2.destroyAllWindows()