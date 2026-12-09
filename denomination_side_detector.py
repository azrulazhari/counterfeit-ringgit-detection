from app_paths import GROUPS, SESSION_DIR, require_references
import os
from orb_module import orb_match
from ssim_module import ssim_compare


DEBUG_DIR = SESSION_DIR / "debug_denom_side"


def _best_score(test_img, refs, tag):
    best = -1.0
    os.makedirs(DEBUG_DIR, exist_ok=True)

    for i, ref in enumerate(refs):
        orb_score, _, _, _ = orb_match(
            ref,
            test_img,
            os.path.join(DEBUG_DIR, f"{tag}_{i:03d}_orb.png"),
        )
        ssim_score, _, _, _ = ssim_compare(
            ref,
            test_img,
            os.path.join(DEBUG_DIR, f"{tag}_{i:03d}_ssim.png"),
        )
        combo = 0.7 * float(orb_score) + 0.3 * float(ssim_score)
        if combo > best:
            best = combo
    return best


def detect_denomination_and_side(test_img):
    """
    Returns:
      denomination (str): RM50 / RM100
      side (str): FRONT / BACK
      scores (dict): {'RM50_FRONT':..., 'RM50_BACK':..., 'RM100_FRONT':..., 'RM100_BACK':...}
    """
    refs = {group: require_references(group, "train", "genuine") for group in GROUPS}

    scores = {}
    for k, v in refs.items():
        scores[k] = _best_score(test_img, v, k.lower())

    best_cls = max(scores, key=lambda k: scores[k])
    denomination = "RM100" if best_cls.startswith("RM100") else "RM50"
    side = "FRONT" if best_cls.endswith("FRONT") else "BACK"
    return denomination, side, scores
