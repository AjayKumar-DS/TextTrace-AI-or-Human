from src.pipeline import step1_detect_ai_or_human as step1


def test_step1_imports():
    assert callable(step1.detect_ai_or_human)


def test_step1_prediction_if_model_exists():
    if not step1.MODEL_PATH.exists():
        return
    label, confidence = step1.detect_ai_or_human("This is a short test sentence.")
    assert 0.0 <= confidence <= 1.0
