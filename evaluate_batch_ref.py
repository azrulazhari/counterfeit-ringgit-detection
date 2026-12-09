from app_paths import SESSION_DIR, config_path, require_references
import os
import json
import re
from orb_module import orb_match
from ssim_module import ssim_compare
from ocr_module import read_serial

DEBUG_DIR   = str(SESSION_DIR / "debug_dual_back")

# Genuine RM50 serial pattern: 2 capital letters + 7 digits + optional trailing alnum
SERIAL_RE = re.compile(r"^[A-Z]{2}[0-9]{7}[A-Z0-9]?$")

def _serial_valid(s):
    return bool(s) and bool(SERIAL_RE.match(s.strip()))

def load_dual_cfg():
    path = config_path("dual_thresholds_rm50_back.json")
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        return json.load(f)


def best_match_against_refs(test_path_preprocessed, ref_paths, out_dir, tag):
    best = {
        "score": -1.0, "ref": None,
        "orb": 0.0, "ssim": 0.0,
        "orb_details": {}, "ssim_details": {},
        "debug_orb": None, "debug_ssim": None,
    }
    os.makedirs(out_dir, exist_ok=True)
    for ref_path in ref_paths:
        orb_out  = os.path.join(out_dir, f"{tag}_orb_{os.path.basename(ref_path)}.png")
        ssim_out = os.path.join(out_dir, f"{tag}_ssim_{os.path.basename(ref_path)}.png")
        orb_score,  _, orb_saved,  orb_det  = orb_match(ref_path, test_path_preprocessed, orb_out)
        ssim_score, _, ssim_saved, ssim_det = ssim_compare(ref_path, test_path_preprocessed, ssim_out)
        combo = 0.65 * float(orb_score) + 0.35 * float(ssim_score)
        if combo > best["score"]:
            best.update({
                "score": combo, "ref": ref_path,
                "orb": float(orb_score), "ssim": float(ssim_score),
                "orb_details": orb_det or {}, "ssim_details": ssim_det or {},
                "debug_orb": orb_saved, "debug_ssim": ssim_saved,
            })
    return best

def verify_dual_back(test_path_preprocessed, original_path=None):
    gen_refs = require_references("RM50_BACK", "train", "genuine")
    fak_refs = require_references("RM50_BACK", "train", "counterfeit")

    os.makedirs(DEBUG_DIR, exist_ok=True)

    # ── Step 1: Visual matching ───────────────────────────────────────────────
    best_gen = best_match_against_refs(test_path_preprocessed, gen_refs, DEBUG_DIR, "GEN")
    best_fak = best_match_against_refs(test_path_preprocessed, fak_refs, DEBUG_DIR, "FAK")

    margin     = float(best_gen["score"]) - float(best_fak["score"])
    confidence = abs(margin)

    cfg           = load_dual_cfg()
    gen_score_min = float(cfg.get("gen_score_min", 45.0)) if cfg else 45.0
    fak_score_min = float(cfg.get("fak_score_min", 45.0)) if cfg else 45.0

    FAK_STRONG = 55.0;  FAK_MARGIN = -1.5
    HIGH_CONF  =  6.0;  MED_CONF   =  3.0

    if float(best_fak["score"]) >= FAK_STRONG and margin <= FAK_MARGIN:
        visual_verdict = "COUNTERFEIT"
    elif confidence >= HIGH_CONF:
        visual_verdict = "GENUINE" if margin > 0 else "COUNTERFEIT"
    elif confidence >= MED_CONF:
        if   margin > 0 and float(best_gen["score"]) >= gen_score_min * 0.9:
            visual_verdict = "GENUINE"
        elif margin < 0 and float(best_fak["score"]) >= fak_score_min * 0.9:
            visual_verdict = "COUNTERFEIT"
        else:
            visual_verdict = "SUSPICIOUS"
    else:
        visual_verdict = "SUSPICIOUS"

    final = visual_verdict   # may be upgraded to COUNTERFEIT by serial check

    # Technical lines shown in the REASONS panel
    ref_gen_name = os.path.basename(best_gen["ref"]) if best_gen["ref"] else "none"
    ref_fak_name = os.path.basename(best_fak["ref"]) if best_fak["ref"] else "none"
    tech_reasons = [
        f"Visual score vs genuine: {best_gen['score']:.1f}%  "
        f"(ORB={best_gen['orb']:.1f}, SSIM={best_gen['ssim']:.1f})  ref: {ref_gen_name}",
        f"Visual score vs counterfeit: {best_fak['score']:.1f}%  "
        f"(ORB={best_fak['orb']:.1f}, SSIM={best_fak['ssim']:.1f})  ref: {ref_fak_name}",
        f"Score margin (genuine - counterfeit): {margin:+.1f}",
    ]

    # ── Step 2: Serial number OCR ─────────────────────────────────────────────
    # Minimum OCR confidence needed to trust the result
    OCR_CONF_MIN = 35.0

    if original_path:
        ocr = read_serial(original_path)
    else:
        ocr = {"top_serial_display":"","right_serial_display":"",
               "top_serial":"","right_serial":"",
               "serial":"","serial_display":"",
               "confidence":0.0}

    top_disp   = ocr.get("top_serial_display",  "").strip()
    right_disp = ocr.get("right_serial_display", "").strip()
    top_core   = ocr.get("top_serial",  "").strip()
    right_core = ocr.get("right_serial","").strip()
    ocr_conf   = float(ocr.get("confidence", 0.0))

    top_valid   = _serial_valid(top_disp)
    right_valid = _serial_valid(right_disp)

    # ── Serial decision ───────────────────────────────────────────────────────
    # RULE 1 — FORMAT CHECK
    #   A genuine RM50 serial is always: 2 letters + 7 digits + optional letter/digit
    #   If OCR reads something that doesn't fit this pattern, the note is suspicious.
    #
    # RULE 2 — DO NOT compare top vs right
    #   On genuine RM50 notes, the top serial and right serial are ALWAYS two different
    #   numbers by design. Comparing them would flag every genuine note as counterfeit.

    serial_forced        = False
    serial_format_invalid = False
    serial_anomaly        = False
    serial_reason         = ""   # plain-English sentence shown prominently in GUI

    if ocr_conf >= OCR_CONF_MIN:
        top_bad   = bool(top_disp)   and not top_valid
        right_bad = bool(right_disp) and not right_valid

        if top_bad or right_bad:
            # Which serial is bad?
            bad_label  = "Top" if top_bad else "Right"
            bad_serial = top_disp if top_bad else right_disp

            serial_format_invalid = True
            serial_anomaly        = True
            final                 = "COUNTERFEIT"
            serial_forced         = True

            serial_reason = (
                f"Serial number format is INVALID\n"
                f"{bad_label} serial read: \"{bad_serial}\"\n"
                "Expected format: two letters, seven digits, and an optional trailing letter or digit.\n"
                f"This note\'s serial does not match that format — "
                f"strong indicator of a counterfeit."
            )
            tech_reasons.append(
                f"Serial format invalid: {bad_label}=\"{bad_serial}\" "
                f"does not match [A-Z]{{2}}[0-9]{{7}}[A-Z0-9]? → forced COUNTERFEIT"
            )

        else:
            # Both serials are valid (or not read) — no serial override
            parts = []
            if top_valid:   parts.append(f"top=\"{top_disp}\" OK")
            if right_valid: parts.append(f"right=\"{right_disp}\" OK")
            if parts:
                tech_reasons.append("Serial format check passed: " + ", ".join(parts))
            else:
                tech_reasons.append(
                    f"Serial OCR returned no readable result "
                    f"(confidence {ocr_conf:.0f}%) — visual verdict kept"
                )
    else:
        tech_reasons.append(
            f"Serial OCR confidence too low ({ocr_conf:.0f}%) — "
            "serial check skipped, visual result used"
        )

    # ── Plain-English main verdict reason ────────────────────────────────────
    if not serial_forced:
        if final == "GENUINE":
            serial_reason = (
                "This note matches our genuine RM50 reference images.\n"
                "The print patterns and security features look authentic."
            )
        elif final == "COUNTERFEIT":
            serial_reason = (
                "This note does NOT match our genuine RM50 reference images.\n"
                "The visual patterns differ significantly from a real RM50."
            )
        else:
            serial_reason = (
                "This note is SUSPICIOUS — it partially matches both genuine "
                "and counterfeit references.\n"
                "Please inspect physically or consult your bank."
            )

    return {
        "final":    final,
        "best_gen": best_gen,
        "best_fak": best_fak,
        "margin":   margin,
        "reasons":  tech_reasons,

        # Plain-English explanation (always shown in GUI, not only on COUNTERFEIT)
        "serial_reason": serial_reason,

        # Serial values for the OCR panel
        "serial":               top_core   or right_core,
        "serial_display":       top_disp   or right_disp,
        "top_serial":           top_core,
        "top_serial_display":   top_disp,
        "right_serial":         right_core,
        "right_serial_display": right_disp,

        # Flags
        "serial_anomaly":        serial_anomaly,
        "serial_format_invalid": serial_format_invalid,
        "serial_forced":         serial_forced,
        "ocr_confidence":        ocr_conf,
    }


if __name__ == "__main__":
    print("Use via GUI: verify_dual_back(preprocessed_path, original_path=raw_path)")