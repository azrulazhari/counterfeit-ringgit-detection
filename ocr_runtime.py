"""Discover and validate the external OCR executable without import-time work."""
from functools import lru_cache
import os
import shutil
import subprocess


class OCRUnavailable(RuntimeError):
    """Required OCR could not run."""


@lru_cache(maxsize=8)
def _validate(executable, tessdata_prefix):
    try:
        result = subprocess.run([executable, "--list-langs"], check=True,
                                capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError) as exc:
        raise OCRUnavailable(
            f"Could not query Tesseract at {executable}. Check the installation, "
            "RINGGIT_TESSERACT_CMD and TESSDATA_PREFIX."
        ) from exc
    if "eng" not in result.stdout.splitlines():
        raise OCRUnavailable(
            "Tesseract English language data (eng.traineddata) is unavailable. "
            "Install it, check TESSDATA_PREFIX, and run tesseract --list-langs."
        )


def tesseract_executable():
    override = os.environ.get("RINGGIT_TESSERACT_CMD")
    executable = shutil.which(os.path.expanduser(override) if override else "tesseract")
    if not executable:
        raise OCRUnavailable(
            "Tesseract executable not found. Install Tesseract and add it to PATH, "
            "or set RINGGIT_TESSERACT_CMD to the full executable path."
        )
    _validate(executable, os.environ.get("TESSDATA_PREFIX"))
    return executable


def run_tesseract(arguments):
    try:
        subprocess.run([tesseract_executable(), *arguments], check=True,
                       capture_output=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        raise OCRUnavailable(
            "Tesseract could not complete serial OCR. Check Tesseract, its English "
            "language data, and write access to RINGGIT_RUNTIME_DIR."
        ) from exc
