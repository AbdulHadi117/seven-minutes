"""One-command setup: python setup.py"""
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).parent
VENV = ROOT / ".venv"
MIN_PYTHON = (3, 12)


def main():
    if sys.version_info[:2] < MIN_PYTHON:
        sys.exit(f"Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+ required, found {sys.version.split()[0]}.")
    if not VENV.exists():
        venv.create(VENV, with_pip=True)
    py = str(VENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python"))
    subprocess.check_call([py, "-m", "pip", "install", "--upgrade", "pip"])
    subprocess.check_call([py, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")])
    subprocess.check_call([py, "-m", "spacy", "download", "en_core_web_sm"])
    subprocess.check_call([py, "-c", "import nltk; nltk.download('vader_lexicon')"])
    print("Setup complete.")


if __name__ == "__main__":
    main()