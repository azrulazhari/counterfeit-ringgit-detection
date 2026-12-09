from app_paths import SESSION_DIR, require_references
import os
from orb_module import orb_match
from ssim_module import ssim_compare


DEBUG_DIR = SESSION_DIR / "debug_side"


def best_score(test_img, refs, tag):
    best = -1
    os.makedirs(DEBUG_DIR, exist_ok=True)

    for ref in refs:
        orb_score,_,_,_ = orb_match(ref, test_img,
            os.path.join(DEBUG_DIR,f"{tag}_orb.png"))
        ssim_score,_,_,_ = ssim_compare(ref, test_img,
            os.path.join(DEBUG_DIR,f"{tag}_ssim.png"))

        combo = 0.7*orb_score + 0.3*ssim_score

        if combo > best:
            best = combo

    return best


def detect_side(test_img):
    front_refs = require_references("RM50_FRONT", "train", "genuine")
    back_refs = require_references("RM50_BACK", "train", "genuine")

    front_score = best_score(test_img, front_refs, "front")
    back_score  = best_score(test_img, back_refs, "back")

    if front_score > back_score:
        return "FRONT", front_score, back_score
    else:
        return "BACK", front_score, back_score