import cv2
from insightface.app import FaceAnalysis

# Create the detector
app = FaceAnalysis()

# Load the model (CPU)
app.prepare(ctx_id=-1)

# Read the image
image = cv2.imread("images/crowd.jpg")

# Check if the image was loaded
if image is None:
    print("❌ Could not load image.")
    exit()

# Detect faces
faces = app.get(image)
for face in faces:
    print(face.bbox)

# Print how many faces were found
print(f"✅ Faces detected: {len(faces)}")

# Draw rectangles around each face
for face in faces:
    x1, y1, x2, y2 = face.bbox.astype(int)

    cv2.rectangle(
        image,
        (x1, y1),
        (x2, y2),
        (0, 255, 0),
        2
    )
    print(face.age)
    print(face.gender)
    print(face.embedding)

# Show the result
cv2.imshow("Detected Faces", image)
cv2.waitKey(0)
cv2.destroyAllWindows()