import py_compile
from pathlib import Path

APP_FILE = Path(__file__).resolve().parents[1] / "app" / "app.py"


def test_app_compiles():
    py_compile.compile(str(APP_FILE), doraise=True)
