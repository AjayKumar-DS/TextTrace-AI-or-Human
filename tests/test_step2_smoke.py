from src.pipeline import step2_detect_llm as step2


def test_step2_imports():
    assert callable(step2.detect_llm)
