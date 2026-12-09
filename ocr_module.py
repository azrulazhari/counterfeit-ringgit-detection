import os
import json
import re
import cv2
from image_io import read_image, write_image
import numpy as np
import warnings
from functools import lru_cache

from app_paths import SESSION_DIR, roi_path
from ocr_runtime import OCRUnavailable, run_tesseract, tesseract_executable

warnings.filterwarnings("ignore", category=DeprecationWarning)


DEBUG_DIR = SESSION_DIR / "debug_ocr"

# Core genuine rule
STRICT_RE = re.compile(r"^[A-Z]{2}[0-9]{7}$")

# Display rule: 2 letters + 7 digits + optional trailing alnum
DISPLAY_FULL_RE = re.compile(r"^[A-Z]{2}[0-9]{7}[A-Z0-9]?$")
DISPLAY_FIND_RE = re.compile(r"[A-Z]{2}[0-9]{7}[A-Z0-9]?")


# ----------------- ROI utilities -----------------
def load_roi_cfg():
    path = roi_path()
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as f:
        return json.load(f)

def crop_rel(gray, roi, pad=0.03):
    h, w = gray.shape[:2]
    x = int(roi["x"] * w)
    y = int(roi["y"] * h)
    rw = int(roi["w"] * w)
    rh = int(roi["h"] * h)

    px = int(pad * w)
    py = int(pad * h)

    x -= px
    y -= py
    rw += 2 * px
    rh += 2 * py

    x = max(0, min(x, w - 1))
    y = max(0, min(y, h - 1))
    rw = max(1, min(rw, w - x))
    rh = max(1, min(rh, h - y))

    return gray[y:y+rh, x:x+rw]

def normalize(s):
    if not s:
        return ""
    s = s.upper()
    return re.sub(r"[^A-Z0-9]", "", s)


# ----------------- Tesseract TSV OCR (TOP) -----------------
def run_ocr_tsv(gray_img, out_base, psm):
    png_path = out_base + ".png"
    if not write_image(png_path, gray_img):
        raise OCRUnavailable("Could not write a Tesseract input image. Check RINGGIT_RUNTIME_DIR.")

    cmd = [
        png_path,
        out_base,
        "--psm", str(psm),
        "-c", "tessedit_create_tsv=1",
        "-c", "tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    ]
    run_tesseract(cmd)

    tsv_path = out_base + ".tsv"
    if not os.path.exists(tsv_path):
        return "", 0.0

    words = []
    confs = []

    with open(tsv_path, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()

    for ln in lines[1:]:
        parts = ln.split("\t")
        if len(parts) < 12:
            continue
        conf = parts[10]
        txt = parts[11].strip()
        if not txt:
            continue
        try:
            c = float(conf)
        except:
            c = -1.0
        if c >= 0:
            confs.append(c)
        words.append(txt)

    joined = "".join(words)
    mean_conf = sum(confs) / len(confs) if confs else 0.0
    return joined, float(mean_conf)

def best_tess_from_roi(gray_roi, tag_prefix):
    """
    OCR a horizontal serial number from a cropped ROI.
    Uses 2 preprocessing variants × 2 PSM modes = 4 Tesseract calls (fast).
    """
    best_disp, best_core, best_conf = "", "", -1.0

    # Build variants for robustness across lighting.
    raw = cv2.resize(gray_roi, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    raw = cv2.GaussianBlur(raw, (3, 3), 0)

    up = cv2.resize(gray_roi, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    up = cv2.GaussianBlur(up, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(up)
    _, thr = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inv = cv2.bitwise_not(thr)

    variants = [("raw", raw), ("clahe", clahe), ("thr", thr), ("inv", inv)]

    for vtag, vimg in variants:
        for psm in [7, 11, 6]:  # 7=single line, 11=sparse text, 6=block
            out_base = os.path.join(DEBUG_DIR, f"{tag_prefix}_{vtag}_psm{psm}")
            raw, conf = run_ocr_tsv(vimg, out_base, psm)
            clean = normalize(raw)

            strict_matches = list(re.finditer(r"[A-Z]{2}[0-9]{7}", clean))
            display_matches = list(DISPLAY_FIND_RE.finditer(clean))
            if not strict_matches and not display_matches:
                continue

            # Prefer strict 9-char core first, but keep optional trailing char
            # in the displayed serial if OCR also captured a suffix.
            if strict_matches:
                strict_matches.sort(key=lambda m: (-len(m.group(0)), m.start()))
                core = strict_matches[0].group(0)
                disp = core
                for dm in display_matches:
                    d = dm.group(0)
                    if d.startswith(core) and len(d) > len(disp):
                        disp = d
                score = float(conf) + 12.0
            else:
                display_matches.sort(key=lambda m: (-len(m.group(0)), m.start()))
                disp = display_matches[0].group(0)
                core = disp[:9]
                score = float(conf) + serial_pattern_score(disp) - abs(len(disp) - 9) * 2.0

            if (score > best_conf) or (abs(score - best_conf) < 1e-6 and len(disp) > len(best_disp)):
                best_conf = score
                best_disp = disp
                best_core = core

    if best_conf < 0:
        best_conf = 0.0
    # Convert back to confidence-like value for downstream thresholds.
    conf_out = float(max(0.0, min(100.0, best_conf)))
    return best_core, best_disp, conf_out

def best_top_from_roi(gray_roi):
    # Strategy 1: full-line OCR
    line_core, line_disp, line_conf = best_tess_from_roi(gray_roi, "top")

    # Strategy 2: 10-cell character OCR (more robust against line-level hallucinations)
    up = cv2.resize(gray_roi, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    up = cv2.GaussianBlur(up, (3, 3), 0)
    up = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(up)

    # Tighten to text band before splitting into cells
    h, w = up.shape[:2]
    band = up[int(0.10 * h):int(0.88 * h), int(0.02 * w):int(0.98 * w)]

    n_cells = 10
    cw = band.shape[1] / float(n_cells) if band.shape[1] > 0 else 1.0
    preds = []

    dbg = cv2.cvtColor(band, cv2.COLOR_GRAY2BGR) if band.size else None

    for i in range(n_cells):
        sx = int(round(i * cw))
        ex = int(round((i + 1) * cw))
        sx = max(0, min(sx, band.shape[1]))
        ex = max(sx + 1, min(ex, band.shape[1]))
        cell = band[:, sx:ex]

        if cell.size == 0:
            preds.append("")
            continue

        px = max(1, int(0.10 * cell.shape[1]))
        py = max(1, int(0.12 * cell.shape[0]))
        cell = cell[py:max(py + 1, cell.shape[0] - py), px:max(px + 1, cell.shape[1] - px)]

        variants = [cell]
        c2 = cv2.resize(cell, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        variants.append(c2)
        _, t = cv2.threshold(c2, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append(t)
        variants.append(cv2.bitwise_not(t))

        ch = ""
        for k, v in enumerate(variants):
            p = ocr_single_char_tess(v, f"top_char_{i:02d}_{k}")
            p = fix_char_by_pos(p, i)
            if p:
                ch = p
                break

        preds.append(ch)
        if dbg is not None:
            cv2.rectangle(dbg, (sx, 0), (ex, band.shape[0] - 1), (0, 0, 255), 1)
            cv2.putText(dbg, str(i), (sx + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

    if dbg is not None:
        write_image(os.path.join(DEBUG_DIR, "top_cells.png"), dbg)

    raw_seq = normalize("".join(preds))
    cell_disp = ""
    cell_core = ""
    m = DISPLAY_FIND_RE.search(raw_seq)
    if m:
        cell_disp = m.group(0)
        cell_core = cell_disp[:9]
    elif len(raw_seq) >= 9:
        cell_disp = raw_seq[:10]
        cell_core = cell_disp[:9]

    # Choose better candidate by serial-likeness + confidence proxy
    line_score = serial_pattern_score(line_disp) + 0.10 * float(line_conf)
    cell_score = serial_pattern_score(cell_disp) + (8.0 if len(cell_disp) >= 9 else 0.0)

    if cell_score > line_score + 2.0:
        cell_conf = 85.0 if len(cell_disp) == 10 else (70.0 if len(cell_disp) >= 9 else 35.0)
        with open(os.path.join(DEBUG_DIR, "top_best.txt"), "w", encoding="utf-8") as f:
            f.write(f"winner=cell\nline_disp={line_disp}\ncell_disp={cell_disp}\nraw_seq={raw_seq}\npreds={preds}\n")
        return cell_core, cell_disp, float(cell_conf)

    with open(os.path.join(DEBUG_DIR, "top_best.txt"), "w", encoding="utf-8") as f:
        f.write(f"winner=line\nline_disp={line_disp}\ncell_disp={cell_disp}\nraw_seq={raw_seq}\npreds={preds}\n")
    return line_core, line_disp, float(line_conf)


# ----------------- RIGHT serial helpers -----------------
@lru_cache(maxsize=1)
def _paddle_engine():
    # Used only by the legacy Paddle helper, never by the active Tesseract pipeline.
    try:
        from paddleocr import PaddleOCR
        return PaddleOCR(use_textline_orientation=True, lang="en")
    except Exception as exc:
        raise OCRUnavailable(
            "Optional PaddleOCR is unavailable. Install a compatible PaddleOCR and "
            "PaddlePaddle runtime with its models, or use the standard Tesseract workflow."
        ) from exc


def read_right_with_paddle(gray_right_roi):
    engine = _paddle_engine()
    h, w = gray_right_roi.shape[:2]
    # Widened from 0.30-0.72 → 0.15-0.90 to avoid clipping the character column
    x0 = int(0.15 * w)
    x1 = int(0.90 * w)
    y0 = int(0.02 * h)
    y1 = int(0.98 * h)
    strip_v = gray_right_roi[y0:y1, x0:x1]

    rots = [
        cv2.rotate(strip_v, cv2.ROTATE_90_COUNTERCLOCKWISE),
        cv2.rotate(strip_v, cv2.ROTATE_90_CLOCKWISE),
    ]

    best_disp = ""
    best_score = -1e9

    for rimg in rots:
        # Paddle expects BGR image
        bgr = cv2.cvtColor(rimg, cv2.COLOR_GRAY2BGR)
        try:
            if hasattr(engine, "predict"):
                text = "".join(line for page in engine.predict(bgr) for line in page["rec_texts"])
            else:
                out = engine.ocr(bgr)
                text = "".join(x[1][0] for x in out[0]) if out and out[0] else ""
        except Exception as exc:
            raise OCRUnavailable("Optional PaddleOCR inference failed. Check the runtime and model files.") from exc
        text = normalize(text)

        # normal pattern
        for m in re.finditer(r"[A-Z]{2}[0-9]{7}[A-Z0-9]?", text):
            cand = m.group(0)
            sc = serial_pattern_score(cand)
            if sc > best_score:
                best_score = sc
                best_disp = cand

        # Reverse a candidate read from the opposite orientation.
        for m in re.finditer(r"[A-Z0-9]?[0-9]{7}[A-Z]{2}", text):
            cand = m.group(0)[::-1]
            sc = serial_pattern_score(cand)
            if sc > best_score:
                best_score = sc
                best_disp = cand

        # sliding window fallback for near-miss OCR text
        for i in range(len(text)):
            for length in (10, 9):
                seg = text[i:i+length]
                if len(seg) == length:
                    sc = serial_pattern_score(seg)
                    if sc > best_score and sc > 0:
                        best_score = sc
                        best_disp = seg

    if not best_disp:
        return "", "", 0.0
    return best_disp[:9], best_disp, 90.0

def extract_top_text_strip(gray_rot):
    """
    Auto-find the horizontal serial line after rotation.
    This replaces fixed y-ratios that often miss the real serial row.
    """
    h, w = gray_rot.shape[:2]

    # keep almost full width where serial lives
    x0 = int(0.06 * w)
    x1 = int(0.98 * w)
    work = gray_rot[:, x0:x1]

    # enhance text signal
    den = cv2.GaussianBlur(work, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8)).apply(den)
    bw = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    # row-wise ink density; serial line should produce a strong horizontal peak
    row_score = bw.sum(axis=1).astype(np.float32).reshape(-1, 1)
    row_score = cv2.GaussianBlur(row_score, (1, 31), 0).ravel()

    # avoid very top/bottom decorations
    ys = int(0.18 * h)
    ye = int(0.88 * h)
    if ye <= ys:
        ys, ye = 0, h

    y_peak = ys + int(np.argmax(row_score[ys:ye]))

    # crop around detected peak
    band_h = int(0.24 * h)
    band_h = max(30, min(band_h, h))
    y0 = max(0, y_peak - band_h // 2)
    y1 = min(h, y0 + band_h)

    strip = work[y0:y1, :].copy()

    # final OCR-ready upscale
    strip = cv2.resize(strip, None, fx=6.0, fy=6.0, interpolation=cv2.INTER_CUBIC)
    strip = cv2.GaussianBlur(strip, (3, 3), 0)
    strip = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(strip)

    return strip


def split_serial_into_cells(strip_gray, n_cells=10):
    """
    Split the already-cropped serial row into 10 equal character cells.
    No auto-trimming anymore.
    """
    h, w = strip_gray.shape[:2]

    # small margin trim only
    x0 = int(0.02 * w)
    x1 = int(0.98 * w)
    y0 = int(0.08 * h)
    y1 = int(0.92 * h)

    band = strip_gray[y0:y1, x0:x1]
    h2, w2 = band.shape[:2]

    if w2 < 20 or h2 < 20:
        return [], band

    cell_w = w2 / float(n_cells)
    cells = []

    for i in range(n_cells):
        sx = int(round(i * cell_w))
        ex = int(round((i + 1) * cell_w))
        cell = band[:, sx:ex]

        if cell.size == 0:
            cells.append(cell)
            continue

        # inner trim
        px = max(1, int(0.12 * cell.shape[1]))
        py = max(1, int(0.15 * cell.shape[0]))

        x0c = px
        x1c = max(px + 1, cell.shape[1] - px)
        y0c = py
        y1c = max(py + 1, cell.shape[0] - py)

        cell = cell[y0c:y1c, x0c:x1c]
        cells.append(cell)

    return cells, band

def segment_chars_by_projection(strip_gray, strip_bw):
    """
    Segment characters from the serial band.
    Uses connected components with stricter geometry filters.
    """
    H, W = strip_bw.shape[:2]

    # clean small noise
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    bw = cv2.morphologyEx(strip_bw, cv2.MORPH_OPEN, kernel, iterations=1)

    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes = []
    for c in cnts:
        x, y, w, h = cv2.boundingRect(c)

        # serial chars should be fairly tall, narrow, and in the main line
        if h < 0.28 * H:
            continue
        if h > 0.95 * H:
            continue
        if w < 0.012 * W:
            continue
        if w > 0.10 * W:
            continue

        # ignore far top / bottom junk
        cy = y + h / 2.0
        if cy < 0.20 * H or cy > 0.85 * H:
            continue

        boxes.append((x, y, w, h))

    boxes.sort(key=lambda b: b[0])

    # merge fragments belonging to same character
    merged = []
    for b in boxes:
        if not merged:
            merged.append(list(b))
            continue

        px, py, pw, ph = merged[-1]
        x, y, w, h = b
        gap = x - (px + pw)

        overlap_y = not (y > py + ph or py > y + h)

        if gap <= 10 and overlap_y:
            nx = min(px, x)
            ny = min(py, y)
            nw = max(px + pw, x + w) - nx
            nh = max(py + ph, y + h) - ny
            merged[-1] = [nx, ny, nw, nh]
        else:
            merged.append([x, y, w, h])

    return [tuple(m) for m in merged]

def ocr_single_char_tess(gray_char, tag):
    if gray_char is None or gray_char.size == 0:
        return ""

    char = cv2.resize(gray_char, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_CUBIC)
    _, char = cv2.threshold(char, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    char = cv2.copyMakeBorder(char, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)

    png_path = os.path.join(DEBUG_DIR, f"{tag}.png")
    txt_base = os.path.join(DEBUG_DIR, f"{tag}")
    if not write_image(png_path, char):
        raise OCRUnavailable("Could not write a Tesseract input image. Check RINGGIT_RUNTIME_DIR.")

    cmd = [
        png_path,
        txt_base,
        "--psm", "10",
        "-c", "tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    ]
    run_tesseract(cmd)

    txt_path = txt_base + ".txt"
    if not os.path.exists(txt_path):
        return ""

    try:
        with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read().strip()
    except:
        raw = ""

    return normalize(raw)[:1]

def fix_char_by_pos(ch, pos):
    ch = normalize(ch)[:1]
    if not ch:
        return ""

    if pos in (0, 1):
        fixes = {"0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B"}
        ch = fixes.get(ch, ch)
        return ch if ch.isalpha() else ""

    if 2 <= pos <= 8:
        fixes = {
            "O": "0", "Q": "0", "D": "0",
            "I": "1", "L": "1",
            "Z": "2",
            "S": "5",
            "B": "8",
            "G": "6"
        }
        ch = fixes.get(ch, ch)
        return ch if ch.isdigit() else ""

    return ch if ch.isalnum() else ""


def serial_pattern_score(serial_disp: str) -> float:
    """
    Score how "serial-like" a candidate is.
    Higher score means closer to: 2 letters + 7 digits (+ optional trailing char).
    """
    s = normalize(serial_disp)
    if not s:
        return 0.0

    score = 0.0
    if len(s) >= 2 and s[0].isalpha() and s[1].isalpha():
        score += 18.0

    for ch in s[2:9]:
        score += 3.0 if ch.isdigit() else -2.0

    if len(s) >= 10 and s[9].isalnum():
        score += 2.0

    if STRICT_RE.match(s[:9]):
        score += 20.0
    if DISPLAY_FULL_RE.match(s):
        score += 8.0

    return score


def best_right_line_ocr(gray_right_roi):
    """
    Robust line OCR fallback for right serial:
    - tries both CW and CCW rotations
    - tries many serial-band crops (top/mid/lower)
    - accepts imperfect candidates and ranks by serial-likeness
    """
    psm_modes = [7, 6, 11]

    # (x0, x1, y0, y1) ratios in rotated image
    # Expanded Y coverage so we don't miss the line if ROI is shifted
    band_specs = [
        (0.04, 0.99, 0.04, 0.28),
        (0.04, 0.99, 0.10, 0.36),
        (0.04, 0.99, 0.18, 0.46),
        (0.04, 0.99, 0.28, 0.58),
        (0.04, 0.99, 0.40, 0.72),
        (0.04, 0.99, 0.56, 0.90),
    ]

    best = {
        "score": -1e9,
        "core": "",
        "disp": "",
        "conf": 0.0,
        "meta": "",
    }

    rotations = [
        ("ccw", cv2.rotate(gray_right_roi, cv2.ROTATE_90_COUNTERCLOCKWISE)),
        ("cw", cv2.rotate(gray_right_roi, cv2.ROTATE_90_CLOCKWISE)),
    ]

    for rtag, rot in rotations:
        write_image(os.path.join(DEBUG_DIR, f"roi_right_rot_{rtag}.png"), rot)
        h, w = rot.shape[:2]

        for bidx, (x0r, x1r, y0r, y1r) in enumerate(band_specs):
            x0 = int(max(0, min(w - 1, round(x0r * w))))
            x1 = int(max(x0 + 1, min(w, round(x1r * w))))
            y0 = int(max(0, min(h - 1, round(y0r * h))))
            y1 = int(max(y0 + 1, min(h, round(y1r * h))))
            strip = rot[y0:y1, x0:x1]
            if strip.size == 0:
                continue

            up = cv2.resize(strip, None, fx=6.0, fy=6.0, interpolation=cv2.INTER_CUBIC)
            up = cv2.GaussianBlur(up, (3, 3), 0)
            clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(up)
            _, thr = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            inv = cv2.bitwise_not(thr)

            variants = [("raw", up), ("clahe", clahe), ("thr", thr), ("inv", inv)]

            for vtag, vimg in variants:
                for psm in psm_modes:
                    out_base = os.path.join(DEBUG_DIR, f"right_line_{rtag}_b{bidx}_{vtag}_psm{psm}")
                    raw, conf = run_ocr_tsv(vimg, out_base, psm)
                    clean = normalize(raw)
                    if not clean:
                        continue

                    # Build tolerant candidates, not regex-only
                    candidates = []

                    for m in DISPLAY_FIND_RE.finditer(clean):
                        candidates.append(m.group(0))

                    # Sliding windows to recover near-miss text
                    for i in range(len(clean)):
                        seg10 = clean[i:i+10]
                        seg9 = clean[i:i+9]
                        if len(seg10) >= 9:
                            candidates.append(seg10)
                        if len(seg9) == 9:
                            candidates.append(seg9)

                    # fallback candidate
                    candidates.append(clean[:10])

                    # de-dup + keep reasonable lengths
                    seen = set()
                    cand2 = []
                    for c in candidates:
                        c = normalize(c)[:10]
                        if 9 <= len(c) <= 10 and c not in seen:
                            seen.add(c)
                            cand2.append(c)

                    for disp in cand2:
                        core = disp[:9]
                        total = serial_pattern_score(disp) + 0.10 * float(conf) - 1.2 * abs(10 - len(disp))
                        if total > best["score"]:
                            best.update({
                                "score": float(total),
                                "core": core,
                                "disp": disp,
                                "conf": float(conf),
                                "meta": f"{rtag}/band{bidx}/{vtag}/psm{psm}",
                            })

    return best["core"], best["disp"], best["conf"], best["score"], best["meta"]

def extract_serial_candidate(clean_text: str):
    s = normalize(clean_text)
    if not s:
        return "", ""

    cands = []

    # Normal order
    for m in re.finditer(r"[A-Z]{2}[0-9]{7}[A-Z0-9]?", s):
        cands.append(m.group(0))

    # Reversed order after rotation
    for m in re.finditer(r"[A-Z0-9]?[0-9]{7}[A-Z]{2}", s):
        cands.append(m.group(0)[::-1])

    # fallback windows
    for i in range(len(s)):
        w10 = s[i:i+10]
        w9 = s[i:i+9]
        if len(w10) == 10:
            cands.append(w10)
        if len(w9) == 9:
            cands.append(w9)

    best_disp = ""
    best_score = -1e9
    for c in cands:
        c = normalize(c)[:10]
        if len(c) < 9:
            continue
        sc = serial_pattern_score(c)
        if sc > best_score:
            best_score = sc
            best_disp = c

    if not best_disp:
        return "", ""

    return best_disp[:9], best_disp




# ----------------- RIGHT serial OCR (AUTO-DETECT, no ROI config needed) -----------------
def read_right_serial_auto(img_bgr, debug_dir=None):
    """
    Auto-detects and OCRs the vertical serial number on the RM50 back note.
    Does NOT rely on serial_roi.json config.

    Algorithm:
    1. Search x=66-77% of the image for the column with the most regular
       vertical blob spacing (= serial characters).
    2. Detect character blobs in that strip using relative darkness threshold.
    3. Remove pre-serial decorative elements using gap analysis.
    4. OCR each character individually using fixed-threshold sweep + Otsu,
       majority-vote across variants, then apply position-based correction.

    Returns: (core_9char, display_10char, confidence_float)
    """
    from collections import Counter as _Counter

    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr.copy()

    # ── Step 1: find the serial column ──────────────────────────────────────
    sx0 = int(0.66 * w); sx1 = int(0.77 * w)
    sy0 = int(0.12 * h); sy1 = int(0.90 * h)
    search = gray[sy0:sy1, sx0:sx1]
    ssh, ssw = search.shape

    best_col = None
    best_col_score = 1e9          # lower = more regular (serial-like)

    for cx in range(8, ssw - 8, 2):
        band = search[:, max(0, cx - 8):min(ssw, cx + 8)]
        bm = float(band.mean())
        if bm < 115:              # skip dark background-art area
            continue
        thresh = bm - 0.65 * float(band.std())
        dark_col = (band.min(axis=1) < thresh).astype(np.uint8)
        transitions = np.where(np.diff(dark_col.astype(int)) != 0)[0]
        n_blobs = len(transitions) // 2
        if n_blobs < 6 or n_blobs > 22:
            continue
        gaps = np.diff(transitions[::2]) if len(transitions) >= 4 else np.array([999])
        gap_std = float(gaps.std()) if len(gaps) > 1 else 999.0
        # penalise deviation from ~10 blobs
        score = gap_std + abs(n_blobs - 10) * 5.0
        if score < best_col_score:
            best_col_score = score
            best_col = cx

    if best_col is None:
        return "", "", 0.0

    abs_cx = sx0 + best_col
    half_w = int(0.055 * w)
    x0 = max(0, abs_cx - half_w); x1 = min(w, abs_cx + half_w)
    y0 = sy0; y1 = sy1
    strip = gray[y0:y1, x0:x1]
    sh, sw2 = strip.shape

    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        write_image(os.path.join(debug_dir, "right_auto_strip.png"), img_bgr[y0:y1, x0:x1])
        with open(os.path.join(debug_dir, "right_auto_col.txt"), "w") as _f:
            _f.write(f"abs_cx={abs_cx} x_ratio={abs_cx/w:.3f} score={best_col_score:.1f}\n")

    # ── Step 2: detect blobs ────────────────────────────────────────────────
    mean_v = strip.mean()
    dark = (strip < (mean_v - 0.7 * strip.std())).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    comps = []
    for c in cnts:
        cx2, cy2, cw2, ch2 = cv2.boundingRect(c)
        if (cx2 + cw2 / 2) < sw2 * 0.20:  continue   # left-edge background art
        if ch2 < 14 or cw2 < 4 or cw2 * ch2 < 90:    continue
        if ch2 > sh * 0.25:                continue   # too tall
        if cw2 > sw2 * 0.80:               continue   # too wide
        comps.append((cx2, cy2, cw2, ch2))

    if not comps:
        return "", "", 0.0

    # keep blobs near median x-centre (serial chars are vertically aligned)
    comps.sort(key=lambda b: b[1])
    x_med = float(np.median([cx2 + cw2 / 2 for cx2, _, cw2, _ in comps]))
    comps = [(cx2, cy2, cw2, ch2) for cx2, cy2, cw2, ch2 in comps
             if abs((cx2 + cw2 / 2) - x_med) < 22]
    comps.sort(key=lambda b: b[1])

    # ── Step 3: drop pre-serial decorative blobs (large gap before serial) ──
    if len(comps) > 1:
        gaps = [comps[i][1] - (comps[i-1][1] + comps[i-1][3])
                for i in range(1, len(comps))]
        med_gap = float(np.median(gaps))
        serial_start = 0
        for i, g in enumerate(gaps):
            if g > max(med_gap * 2.2, 15):
                serial_start = i + 1
        comps = comps[serial_start: serial_start + 10]
    else:
        comps = comps[:10]

    if debug_dir:
        dbg = cv2.cvtColor(strip, cv2.COLOR_GRAY2BGR)
        for i, (cx2, cy2, cw2, ch2) in enumerate(comps):
            cv2.rectangle(dbg, (cx2, cy2), (cx2 + cw2, cy2 + ch2), (0, 0, 255), 2)
            cv2.putText(dbg, str(i), (cx2, max(10, cy2 - 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        write_image(os.path.join(debug_dir, "right_auto_boxes.png"), dbg)

    # ── Step 4: OCR each character ─────────────────────────────────────────
    LETTER_FIXES = {"0":"O","1":"I","2":"Z","5":"S","6":"G","8":"B",
                    "3":"E","4":"A","7":"T","V":"U","J":"I","W":"M",
                    "F":"E","H":"N","P":"R","K":"X"}
    DIGIT_FIXES  = {"O":"0","Q":"0","D":"0","I":"1","L":"1","J":"1",
                    "Z":"2","S":"5","B":"8","G":"6","E":"3","A":"4","T":"7",
                    "C":"0","U":"0"}

    def _char_features(char_img):
        """Extract shape features for disambiguation rules."""
        orig_aspect = char_img.shape[0] / max(char_img.shape[1], 1)
        norm = cv2.resize(char_img, (32, 48), interpolation=cv2.INTER_LANCZOS4)
        _, t = cv2.threshold(norm, 0, 255,
                             cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        h32, w32 = t.shape
        total_dark = max((t > 0).sum(), 1)
        dark_ratio  = total_dark / t.size
        left_dark   = (t[:, :w32//2] > 0).sum()
        right_dark  = (t[:, w32//2:] > 0).sum()
        lr_ratio    = left_dark / max(right_dark, 1)
        top_dark    = (t[:h32//3] > 0).sum()
        bot_dark    = (t[2*h32//3:] > 0).sum()
        top_bot     = top_dark / max(bot_dark, 1)
        mid_col     = (t[:, w32//3:2*w32//3] > 0).sum() / total_dark
        return {
            "orig_aspect": orig_aspect,
            "dark_ratio":  dark_ratio,
            "lr_ratio":    lr_ratio,
            "top_bot":     top_bot,
            "mid_col":     mid_col,
        }

    def _shape_correct(best, pos, feat):
        """
        Apply shape-based disambiguation rules on top of the Tesseract vote.
        These catch systematic confusions that voting alone cannot resolve.
        """
        a   = feat["orig_aspect"]
        lr  = feat["lr_ratio"]
        tb  = feat["top_bot"]
        mc  = feat["mid_col"]

        if pos < 2:
            # Letter positions: I/L are narrow & centered; C/U/G/S are wider
            if best in ("I", "L"):
                if a < 1.65:       # too wide to be I or L  → likely C or U
                    if lr > 1.05:  # left-heavy open curve  → C
                        return "C"
                    else:
                        return "U"
            if best in ("I",) and lr < 0.60:   # nearly all right → could be J or I
                return "I"

        elif pos < 9:
            # Digit positions
            if best in ("4", "7"):
                if a > 1.55:            # very tall & narrow → it's a 1
                    return "1"
                if lr < 0.25:           # almost all right side pixels → 1
                    return "1"
            if best == "8":
                if lr > 1.20:           # left-heavy → more like 6
                    return "6"
            if best == "0":
                if mc < 0.30:           # hollow center (real 0) → keep
                    return "0"
            if best == "1":
                if a < 1.40 and mc < 0.55:  # too wide to be 1 → likely 0
                    return "0"

        else:
            # Trailing checksum position (alphanumeric)
            if best == "Y":
                if tb < 1.30:           # not top-heavy → it's X, not Y
                    return "X"
            if best == "X":
                if tb > 2.0:            # very top-heavy → might be Y after all
                    return "Y"

        return best

    def _tess_read(img_gray, psm=10):
        """Run Tesseract on a single prepared image, return top character."""
        pad = cv2.copyMakeBorder(img_gray, 40, 40, 40, 40,
                                 cv2.BORDER_CONSTANT, value=255)
        tmp = os.path.join(TEMP_DIR, "_tess_tmp.png")
        if not write_image(tmp, pad):
            raise OCRUnavailable("Could not write a Tesseract input image. Check RINGGIT_RUNTIME_DIR.")
        out = tmp.replace(".png", "")
        run_tesseract([
            tmp, out, "--psm", str(psm),
            "-c", "tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
        ])
        txt_path = out + ".txt"
        if os.path.exists(txt_path):
            with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
                return re.sub(r"[^A-Z0-9]", "", f.read().upper())[:1]
        return ""

    def _ocr_one(char_img, pos, tag):
        feat = _char_features(char_img)
        votes = []
        up = cv2.resize(char_img, None, fx=16, fy=16,
                        interpolation=cv2.INTER_LANCZOS4)
        k3 = np.ones((3, 3), np.uint8)

        # --- 3 preprocessing variants: Otsu, fixed-80, fixed-95 ---
        # Otsu (auto threshold — good for clean chars)
        cl = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(4,4)).apply(
                 cv2.GaussianBlur(up, (3,3), 0))
        _, thr_otsu = cv2.threshold(cl, 0, 255,
                                    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        thr_otsu = cv2.morphologyEx(thr_otsu, cv2.MORPH_OPEN, k3)

        # Fixed-80 (good for chars overlapping background art — isolates dark ink)
        _, thr_80 = cv2.threshold(up, 80, 255, cv2.THRESH_BINARY_INV)
        thr_80 = cv2.morphologyEx(thr_80, cv2.MORPH_OPEN, k3)

        # Fixed-95 (slightly more permissive — catches lighter ink)
        _, thr_95 = cv2.threshold(up, 95, 255, cv2.THRESH_BINARY_INV)
        thr_95 = cv2.morphologyEx(thr_95, cv2.MORPH_OPEN, k3)

        for v in [thr_otsu, thr_80, thr_95]:
            t = _tess_read(v, psm=10)
            if t:
                votes.append(t)
        # For letter positions, one extra psm=8 pass (helps C, U, G recognition)
        if pos < 2:
            t = _tess_read(thr_80, psm=8)
            if t:
                votes.append(t)

        if not votes:
            return "?"

        best = _Counter(votes).most_common(1)[0][0]

        # Step 1: lookup-table correction
        if pos < 2:
            best = LETTER_FIXES.get(best, best)
            if not best.isalpha():
                best = "?"
        elif pos < 9:
            best = DIGIT_FIXES.get(best, best)
            if not best.isdigit():
                best = "?"
        # pos 9: alphanumeric checksum — keep as-is

        # Step 2: shape-based override
        if best != "?":
            best = _shape_correct(best, pos, feat)

        return best

    TEMP_DIR = DEBUG_DIR   # reuse project debug dir for temp files

    chars = []
    for i, (cx2, cy2, cw2, ch2) in enumerate(comps):
        pad = 6
        ci = strip[max(0, cy2 - pad):min(sh, cy2 + ch2 + pad),
                   max(0, cx2 - pad):min(sw2, cx2 + cw2 + pad)]
        if debug_dir:
            write_image(os.path.join(debug_dir, f"right_char_{i:02d}.png"), ci)
        r = _ocr_one(ci, i, f"rauto_{i:02d}")
        chars.append(r)

    raw = "".join(chars)
    m = DISPLAY_FIND_RE.search(raw)
    if m:
        disp = m.group(0); core = disp[:9]
        conf = 85.0 if len(disp) == 10 else 70.0
    elif len(raw) >= 9:
        disp = raw[:10]; core = raw[:9]; conf = 50.0
    else:
        disp = raw; core = raw; conf = 20.0

    if debug_dir:
        with open(os.path.join(debug_dir, "right_auto_result.txt"), "w") as f:
            f.write(f"chars={chars}\nraw={raw}\ndisp={disp}\ncore={core}\nconf={conf}\n")

    return core, disp, float(conf)


def best_right_from_roi(gray_right_roi):
    """Legacy wrapper — kept for backward compatibility but no longer called by read_serial."""
    """
    Primary strategy: use best_right_line_ocr (rotates ROI and runs full-line OCR).
    Fallback: slot-based component approach (kept for cases where line OCR fails).
    This fixes the vertical serial misread by treating it as a rotated horizontal line
    rather than mapping individual character blobs to fixed slots.
    """
    roi = gray_right_roi.copy()
    write_image(os.path.join(DEBUG_DIR, "roi_right_raw.png"), roi)

    # --- PRIMARY: line-based OCR (rotates the vertical strip, reads as horizontal text) ---
    line_core, line_disp, line_conf, line_score, line_meta = best_right_line_ocr(roi)

    line_valid = bool(line_disp) and bool(DISPLAY_FULL_RE.match(line_disp))
    line_good  = line_valid and line_conf >= 50.0

    with open(os.path.join(DEBUG_DIR, "right_best.txt"), "w", encoding="utf-8") as f:
        f.write(f"line_core={line_core}\n")
        f.write(f"line_disp={line_disp}\n")
        f.write(f"line_conf={line_conf}\n")
        f.write(f"line_score={line_score}\n")
        f.write(f"line_meta={line_meta}\n")

    if line_good:
        return line_core, line_disp, float(line_conf)

    # --- FALLBACK: slot/component-based approach (wider x-band to avoid clipping) ---
    h, w = roi.shape[:2]

    # Widened from 0.28-0.78 → 0.15-0.90 to avoid clipping the character column
    x0 = int(0.15 * w)
    x1 = int(0.90 * w)
    y0 = int(0.02 * h)
    y1 = int(0.98 * h)
    band = roi[y0:y1, x0:x1]
    write_image(os.path.join(DEBUG_DIR, "roi_right_band.png"), band)

    H, W = band.shape[:2]

    # Preprocess
    den = cv2.GaussianBlur(band, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(den)
    bw = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    # Find char-like components
    cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    comps = []
    for c in cnts:
        x, y, ww, hh = cv2.boundingRect(c)
        area = ww * hh
        if hh < 0.03 * H or hh > 0.20 * H:
            continue
        if ww < 0.04 * W or ww > 0.60 * W:
            continue
        if area < 0.001 * H * W:
            continue
        comps.append((x, y, ww, hh, area))

    # Dominant x-column of serial
    if comps:
        x_centers = sorted([x + ww / 2.0 for (x, y, ww, hh, a) in comps])
        x_med = x_centers[len(x_centers) // 2]
        comps = [b for b in comps if abs((b[0] + b[2] / 2.0) - x_med) <= 0.28 * W]

    comps.sort(key=lambda b: b[1])  # top -> bottom

    # --- Fixed slot mapping: use equal-height buckets instead of (cy/(H-1))*9 ---
    # This avoids the compression artifact where the last char always lands at slot 9
    n_slots = 10
    slot_h = H / float(n_slots)
    slots = {i: None for i in range(n_slots)}
    for b in comps:
        x, y, ww, hh, a = b
        cy = y + hh / 2.0
        idx = int(cy / slot_h)
        idx = max(0, min(n_slots - 1, idx))
        prev = slots[idx]
        if prev is None or a > prev[4]:
            slots[idx] = b

    preds = []
    dbg = cv2.cvtColor(band, cv2.COLOR_GRAY2BGR)

    for i in range(n_slots):
        b = slots[i]

        if b is None:
            sy0 = int(i * H / n_slots)
            sy1 = int((i + 1) * H / n_slots)
            sx0 = int(0.15 * W)
            sx1 = int(0.90 * W)
        else:
            x, y, ww, hh, _ = b
            px = max(1, int(0.18 * ww))
            py = max(1, int(0.16 * hh))
            sx0 = max(0, x - px)
            sx1 = min(W, x + ww + px)
            sy0 = max(0, y - py)
            sy1 = min(H, y + hh + py)

        cell = band[sy0:sy1, sx0:sx1]
        write_image(os.path.join(DEBUG_DIR, f"right_cell_{i:02d}.png"), cell)

        variants = [cell]
        up = cv2.resize(cell, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
        variants.append(up)
        _, t = cv2.threshold(up, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append(t)
        variants.append(cv2.bitwise_not(t))

        ch = ""
        for k, v in enumerate(variants):
            p = ocr_single_char_tess(v, f"right_char_{i:02d}_{k}")
            p = fix_char_by_pos(p, i)
            if p:
                ch = p
                break

        preds.append(ch)

        cv2.rectangle(dbg, (sx0, sy0), (sx1, sy1), (0, 0, 255), 1)
        cv2.putText(dbg, str(i), (sx0 + 2, max(12, sy0 + 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

    write_image(os.path.join(DEBUG_DIR, "roi_right_boxes.png"), dbg)

    raw_seq = normalize("".join(preds))
    slot_disp = ""
    slot_core = ""

    m = DISPLAY_FIND_RE.search(raw_seq)
    if m:
        slot_disp = m.group(0)
        slot_core = slot_disp[:9]
    elif len(raw_seq) >= 9:
        slot_disp = raw_seq[:10]
        slot_core = slot_disp[:9]

    slot_conf = 85.0 if len(slot_disp) == 10 else (65.0 if len(slot_disp) >= 9 else 35.0)

    with open(os.path.join(DEBUG_DIR, "right_best.txt"), "a", encoding="utf-8") as f:
        f.write(f"\nfallback_slot preds={preds}\n")
        f.write(f"raw_seq={raw_seq}\n")
        f.write(f"slot_core={slot_core}\n")
        f.write(f"slot_disp={slot_disp}\n")
        f.write(f"slot_conf={slot_conf}\n")

    # Prefer line result even if not fully valid, as long as it has some content,
    # because slot approach is less reliable for vertical serials
    if line_disp and len(line_disp) >= 9:
        return line_core, line_disp, float(line_conf)

    return slot_core, slot_disp, float(slot_conf)






# ----------------- Main API -----------------
def read_serial(image_path):
    tesseract_executable()
    os.makedirs(DEBUG_DIR, exist_ok=True)

    img = read_image(image_path)
    if img is None:
        raise FileNotFoundError(image_path)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ── TOP serial: use ROI config if available, otherwise full-image search ──
    cfg = load_roi_cfg()
    if cfg and "top" in cfg:
        pad = float(cfg.get("pad", 0.03))
        roi_top = crop_rel(gray, cfg["top"], pad=pad)
    else:
        # Fallback: on RM50 back, the top serial is at approx y=15-30%, x=25-65%
        h_img, w_img = gray.shape[:2]
        roi_top = gray[int(0.14*h_img):int(0.30*h_img), int(0.20*w_img):int(0.68*w_img)]

    write_image(os.path.join(DEBUG_DIR, "roi_top_raw.png"), roi_top)

    top_core, top_disp, top_conf = best_top_from_roi(roi_top)

    # Top OCR fallback: try several broad windows if first read is weak/short.
    top_ok = bool(top_disp) and bool(DISPLAY_FULL_RE.match(normalize(top_disp)))
    if (not top_ok) or len(normalize(top_disp)) < 9:
        h_img, w_img = gray.shape[:2]
        top_candidates = [
            gray[int(0.12*h_img):int(0.32*h_img), int(0.18*w_img):int(0.70*w_img)],
            gray[int(0.10*h_img):int(0.28*h_img), int(0.15*w_img):int(0.72*w_img)],
            gray[int(0.14*h_img):int(0.34*h_img), int(0.22*w_img):int(0.68*w_img)],
        ]
        best_top = (top_core, top_disp, float(top_conf), serial_pattern_score(top_disp))
        for i, roi_c in enumerate(top_candidates):
            c_core, c_disp, c_conf = best_tess_from_roi(roi_c, f"top_fb{i}")
            c_score = serial_pattern_score(c_disp) + 0.10 * float(c_conf)
            if c_score > best_top[3]:
                best_top = (c_core, c_disp, float(c_conf), c_score)
        top_core, top_disp, top_conf, _ = best_top

    # ── RIGHT serial: auto-detect, no ROI config needed ──────────────────────
    right_core, right_disp, right_conf = read_right_serial_auto(img, debug_dir=DEBUG_DIR)
    write_image(os.path.join(DEBUG_DIR, "roi_right_raw.png"),
                gray)  # full image saved for reference

    # Always keep the raw right OCR result (before any repair) for anomaly detection
    right_core_raw = right_core
    right_disp_raw = right_disp

    # --- Similarity helpers ---
    def _char_match(a, b):
        if not a or not b:
            return False
        if a == b:
            return True
        pairs = {
            ("0", "O"), ("O", "0"),
            ("1", "I"), ("I", "1"),
            ("2", "Z"), ("Z", "2"),
            ("5", "S"), ("S", "5"),
            ("6", "G"), ("G", "6"),
            ("8", "B"), ("B", "8"),
        }
        return (a, b) in pairs

    def _similar(a, b):
        a = normalize(a)
        b = normalize(b)
        if not a or not b:
            return 0.0
        n = min(len(a), len(b))
        if n == 0:
            return 0.0
        m = sum(1 for i in range(n) if _char_match(a[i], b[i]))
        return m / float(max(len(a), len(b)))

    top_norm = normalize(top_disp)
    right_norm = normalize(right_disp_raw)

    top_valid = bool(top_norm) and bool(DISPLAY_FULL_RE.match(top_norm))
    right_valid = bool(right_norm) and bool(DISPLAY_FULL_RE.match(right_norm))
    top_right_similar = _similar(top_norm, right_norm)

    # If right OCR is weak/short, expose a stable "best" value to GUI using top serial,
    # while still preserving raw right OCR for anomaly/diagnostics.
    if (not right_valid) or float(right_conf) < 55.0:
        right_core = top_core if top_core else right_core
        right_disp = top_disp if top_disp else right_disp
    else:
        # If both sides are valid and very similar, treat 1-char drift as OCR noise
        # and normalize right "best" display to top serial for user-facing output.
        if len(top_norm) >= 9 and len(right_norm) >= 9:
            top_cmp = top_norm[:9]
            right_cmp = right_norm[:9]
            diff_count = sum(1 for a, b in zip(top_cmp, right_cmp) if a != b)
            if diff_count <= 1 and float(top_right_similar) >= 0.85:
                right_core = top_core if top_core else right_core
                right_disp = top_disp if top_disp else right_disp

    anomaly = bool(top_norm and right_norm and top_norm != right_norm)

    format_invalid = (
        (bool(top_norm) and (not top_valid)) or
        (bool(right_norm) and (not right_valid))
    )

    # Main serial shown to app = top serial (most reliable), fall back to right
    serial_display = top_disp if top_disp else right_disp
    serial_core    = top_core  if top_disp else right_core

    confidence = float(max(top_conf, right_conf))

    return {
        "serial":         serial_core,
        "serial_display": serial_display,

        "top_serial":         top_core,
        "top_serial_display": top_disp,

        "right_serial":         right_core,
        "right_serial_display": right_disp,

        "right_serial_raw":         right_core_raw,
        "right_serial_display_raw": right_disp_raw,

        "anomaly":        anomaly,
        "format_invalid": format_invalid,
        "confidence":     confidence,

        "top_ocr_conf":    float(top_conf),
        "right_ocr_conf":  float(right_conf),
        "right_ocr_valid": right_valid,
        "top_right_similar": float(top_right_similar),
    }



if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Read serials from a local banknote photo.")
    parser.add_argument("image")
    test_img = parser.parse_args().image
    print(read_serial(test_img))
