import numpy as np

def get_face_embedding(model, image):
    faces = model.get(image)

    if len(faces) == 0:
        return None

    # Select the largest detected face
    largest_face = max(
        faces,
        key=lambda face: (
            face.bbox[2] - face.bbox[0]
        ) * (
            face.bbox[3] - face.bbox[1]
        )
    )

    return largest_face.embedding

def cosine_similarity(embedding1, embedding2):
    embedding1 = np.asarray(embedding1)
    embedding2 = np.asarray(embedding2)

    denominator = (
        np.linalg.norm(embedding1) *
        np.linalg.norm(embedding2)
    )

    if denominator == 0:
        return 0.0

    similarity = np.dot(
        embedding1,
        embedding2
    ) / denominator

    return float(similarity)