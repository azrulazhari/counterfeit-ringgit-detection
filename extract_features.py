import os, glob, csv
from orb_module import orb_match
from ssim_module import ssim_compare

TEMPLATE = "output/preprocessed/template/RM50_template_p.png"
GEN_DIR = "output/preprocessed/genuine"
FAK_DIR = "output/preprocessed/counterfeit"
OUT_CSV = "output/features.csv"

def list_imgs(folder):
    exts = ("*.png","*.jpg","*.jpeg","*.PNG","*.JPG","*.JPEG")
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(folder, e)))
    return sorted(files)

def feat_one(img_path):
    orb_score, _, _, orb_details = orb_match(TEMPLATE, img_path, "output/debug/_tmp_orb.png")
    ssim_score, _, _, ssim_details = ssim_compare(TEMPLATE, img_path, "output/debug/_tmp_ssim.png")
    return {
        "orb_score": float(orb_score),
        "good_matches": int(orb_details.get("good_matches", 0)),
        "inlier_ratio": float(orb_details.get("inlier_ratio", 0.0)),
        "ssim_score": float(ssim_score),
        "aligned_ok": int(bool(ssim_details.get("aligned_ok", False))),
    }

def main():
    os.makedirs("output", exist_ok=True)
    rows = []

    for p in list_imgs(GEN_DIR):
        f = feat_one(p)
        rows.append([os.path.basename(p), "GENUINE", f["orb_score"], f["good_matches"],
                     f["inlier_ratio"], f["ssim_score"], f["aligned_ok"]])

    for p in list_imgs(FAK_DIR):
        f = feat_one(p)
        rows.append([os.path.basename(p), "COUNTERFEIT", f["orb_score"], f["good_matches"],
                     f["inlier_ratio"], f["ssim_score"], f["aligned_ok"]])

    with open(OUT_CSV, "w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["file","truth","orb_score","good_matches","inlier_ratio","ssim_score","aligned_ok"])
        w.writerows(rows)

    print("[OK] Saved:", OUT_CSV)

if __name__ == "__main__":
    main()
