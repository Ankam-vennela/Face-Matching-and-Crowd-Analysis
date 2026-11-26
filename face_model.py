from insightface.app import FaceAnalysis

def load_model():
    model = FaceAnalysis(
        name="buffalo_sc",
        allowed_modules=["detection", "recognition"],
        providers=["CPUExecutionProvider"]
    )

    model.prepare(
        ctx_id=-1,
        det_size=(320, 320)
    )

    return model
