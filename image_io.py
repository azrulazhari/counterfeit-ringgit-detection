"""Keep OpenCV's image formats usable with non-ASCII Windows paths."""
from pathlib import Path
import sys

import cv2
import numpy as np


def read_image(path, flags=cv2.IMREAD_COLOR):
    if sys.platform != "win32":
        return cv2.imread(str(path), flags)
    try:
        encoded = Path(path).read_bytes()
    except OSError:
        return None
    if not encoded:
        return None
    return cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), flags)


def write_image(path, image):
    if sys.platform != "win32":
        return cv2.imwrite(str(path), image)
    ok, encoded = cv2.imencode(Path(path).suffix, image)
    if ok:
        Path(path).write_bytes(encoded.tobytes())
    return ok
