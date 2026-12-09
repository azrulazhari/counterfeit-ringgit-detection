# Detection methodology

## Preprocessing

The [GUI](../gui_app.py) resizes the input to a width of 900 pixels while preserving aspect ratio, converts it to grayscale, applies a 5 × 5 Gaussian blur, and applies contrast-limited adaptive histogram equalization (CLAHE) with a clip limit of 2.0 and an 8 × 8 tile grid. The processed image supports visual matching. The original photo remains available for back-side OCR.

## Automatic denomination and side detection

The [detector](../denomination_side_detector.py) compares the processed input with genuine training references in the four supported groups. It ranks each reference with `0.70 × ORB + 0.30 × SSIM`, keeps the highest score per group, and selects the top-scoring group. The GUI rejects weak results and certain ambiguous results using the strongest score and the gap between denomination families. This gate is a heuristic.

## Visual evidence

- **ORB (Oriented FAST and Rotated BRIEF).** The [matcher](../orb_module.py) extracts keypoints and binary descriptors from centered image regions. It uses cross-checked brute-force Hamming matches and filters by descriptor distance. A RANSAC homography estimates geometric inliers when enough good matches are available. The score weights the fraction of good matches at 60% and the inlier ratio at 40%, then scales the result to 0–100.
- **SSIM (structural similarity index).** The [alignment module](../align_module.py) attempts to warp the test image onto the reference using ORB correspondences and a RANSAC homography. The [SSIM module](../ssim_module.py) falls back to resizing when alignment fails and records that condition. It compares inner grayscale regions with scikit-image and clips the scaled score to 0–100.

## Decision fusion

For the selected group, the verifier ranks genuine and counterfeit references separately with `0.65 × ORB + 0.35 × SSIM`. It subtracts the best counterfeit score from the best genuine score. The margin and class-score rules yield `GENUINE`, `COUNTERFEIT`, or `SUSPICIOUS`. A strong counterfeit match can take priority, and moderate margins also require sufficient supporting class scores. These scores are heuristics on a common scale. They are not calibrated probabilities.

The [RM50 front verifier](../reference_dual.py) and [RM100 front verifier](../reference_dual_rm100.py) use their respective shipped threshold files. The [RM50 back verifier](../reference_dual_back.py) and [RM100 back verifier](../reference_dual_rm100_back.py) use built-in defaults when their optional back-side threshold files are absent.

## Back-side serial OCR

The active [Tesseract pipeline](../ocr_module.py) reads serial evidence from the original back photo. The horizontal read uses the configured top region with fallback search windows. The vertical read locates and segments the right-side serial automatically. The GUI lets users calibrate and preview both regions. The top read consumes the saved ROI, while the active right-side read uses automatic localization.

The OCR pipeline normalizes recognized characters and keeps the raw right-side reading for comparison. The verifier checks the two-letter, seven-digit core and considers serial mismatches only when enough evidence is available. Confidence gates and a near-match tolerance reduce overrides from OCR noise. A qualifying format or mismatch finding can override the visual decision to `COUNTERFEIT`. Missing or weak reads may leave a visual verdict without a serial finding. A Tesseract execution failure stops verification.

Front images use visual verification in the GUI. The legacy PaddleOCR helper is separate from the active serial workflow. See [evaluation](evaluation.md) for what was verified.
