# A Software-Based Framework for Detecting Counterfeit Ringgit Notes Using Computer Vision Techniques

![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB)
![Computer vision with OpenCV](https://img.shields.io/badge/Computer%20vision-OpenCV-5C3EE8)
![OCR with Tesseract](https://img.shields.io/badge/OCR-Tesseract-4B5563)
[![GitHub Actions CI](https://github.com/azrulazhari/counterfeit-ringgit-detection/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/azrulazhari/counterfeit-ringgit-detection/actions/workflows/ci.yml)

A Python desktop application that compares photographs of RM50 and RM100 banknotes against local reference images. It detects the denomination and side, combines visual matching scores, and checks serial-number evidence on back images.

**First Runner-Up — SDG Project Competition (University Level)**

**This is an academic research prototype. It is not a certified banknote authentication system.**

## Overview

A banknote photograph can vary with crop, perspective, and lighting. This project explores how a software-only workflow can combine local feature matching, structural similarity, and serial OCR to assess images of selected Malaysian Ringgit notes. Its objectives are to route each supported image automatically, combine complementary evidence, and show the signals behind the result.

| Denomination | Front | Back |
| --- | --- | --- |
| RM50 | Visual verification | Visual verification and serial OCR |
| RM100 | Visual verification | Visual verification and serial OCR |

The Tkinter GUI accepts PNG, JPG, JPEG, and BMP images and shows a preview, detected denomination and side, a verdict, and available diagnostic images. Back-side uploads also support local serial-region calibration.

## Application Screenshots

These are original historical screenshots cropped from the university FYP report. They retain the original interface, branding, banknote imagery, and displayed results. The project author has confirmed permission to publish the FYP source code and these screenshots in this portfolio. That permission applies to this portfolio and does not grant third parties redistribution rights. The verdicts document individual historical cases. Independent classification accuracy remains unevaluated.

![Historical main interface with an empty preview, Upload Image button, disabled verification, and university branding](docs/images/main-interface.png)

*Figure 5.3. Main interface before an image is uploaded.*

![Historical verification screen displaying Genuine with a banknote preview and ORB and SSIM evidence panels](docs/images/genuine-detection.png)

*Figure 6.1. The original application displayed `GENUINE` for this report case.*

![Historical verification screen displaying Counterfeit with a banknote preview and feature-analysis panels](docs/images/counterfeit-detection.png)

*Figure 6.2. The original application displayed `COUNTERFEIT` for this report case.*

See the [technical screenshot gallery](docs/screenshots.md) for the suspicious case, routing, upload, SSIM panel, and error dialog.

## How it works

~~~mermaid
flowchart TD
    A["Upload image"] --> B["Resize, grayscale, blur and CLAHE"]
    B --> C["Detect denomination and side using genuine references"]
    C -->|"Missing references"| X["Show error without a verdict"]
    C -->|"Weak or ambiguous input"| U["Show unsupported input notice"]
    C -->|"RM50 or RM100, front or back"| D["Select verifier and compare genuine and counterfeit references"]
    D -->|"Missing references"| X
    D --> M["ORB and aligned SSIM"]
    M --> E["Visual decision fusion"]
    E -->|"Front"| H["Verdict and diagnostics"]
    E -->|"Back"| F["Run Tesseract on the original image"]
    F -->|"OCR execution failure"| X
    F -->|"OCR completed"| G["Apply confidence-gated serial rules to the visual decision"]
    G --> H
~~~

The GUI resizes the image, converts it to grayscale, applies Gaussian blur, and enhances local contrast with CLAHE. **ORB** matches binary descriptors and measures geometric consistency. **SSIM** compares the inner regions after an alignment attempt. For each reference class, the verifier keeps the best weighted visual match and uses the score margin and decision rules to produce `GENUINE`, `COUNTERFEIT`, or `SUSPICIOUS`. The back-side path also uses confidence-gated serial format and mismatch checks. See the [architecture](docs/architecture.md) and [methodology](docs/methodology.md).

**Stack:** Python and Tkinter for the desktop application, OpenCV and NumPy for image processing, scikit-image for SSIM, Pillow for GUI image display, and Tesseract for active OCR. PaddleOCR is an optional legacy helper outside the GUI workflow.

## Project layout

~~~text
counterfeit-ringgit-detection/
├── gui_app.py                      Desktop entry point
├── app_paths.py                    Resources, references, and runtime paths
├── denomination_side_detector.py   Automatic routing
├── reference_dual*.py              Four denomination and side verifiers
├── orb_module.py, align_module.py, ssim_module.py
├── ocr_module.py, ocr_runtime.py    Serial reading and Tesseract discovery
├── config/                         Shipped threshold and ROI settings
├── tests/                          Automated portability tests
├── docs/                           Architecture, methodology, data, and evaluation
├── requirements.txt
└── SETUP.md
~~~

## Install and run

Use Python 3.10 with Tkinter and a desktop session. From the project directory:

~~~sh
python -m venv .venv
# macOS or Linux. See SETUP.md for Windows activation.
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python gui_app.py
~~~

Install Tesseract with English language data before verifying back images. Supply readable, locally authorized `*_p.png` references for the genuine and counterfeit training folders in each group. The [setup guide](SETUP.md) covers system prerequisites and [dataset provisioning](docs/dataset.md) describes the folder layout.

| Variable | Purpose |
| --- | --- |
| `RINGGIT_DATASET_ROOT` | Private reference root. Defaults to `dataset_split/` beside the source. |
| `RINGGIT_RUNTIME_DIR` | Overrides local storage for uploads, OCR diagnostics, and ROI overrides. |
| `RINGGIT_TESSERACT_CMD` | Optional absolute path to the Tesseract executable. Otherwise the app searches `PATH`. |
| `TESSDATA_PREFIX` | Optional Tesseract language-data directory. The engine must report `eng`. |

## Verification and limitations

All **15 automated tests** passed in a clean **Python 3.10.19** environment. Local checks also verified the Tk GUI launch on **macOS 15.5 Apple Silicon** and **Tesseract 5.5.2**. One private regression sample per denomination and side matched the original implementation. Native Windows and Linux execution and native PaddleOCR inference remain unverified. See the [evaluation report](docs/evaluation.md) for test scope and reproduction commands.

The prototype covers two denominations and depends on the reference set and photo quality. Low-quality images can weaken visual matches or serial reads. The historical train/test split contains overlapping images, so historical accuracy figures are withheld. Future work includes independent note-level evaluation, capture-quality checks, and native desktop testing on Windows and Linux.

## Recognition and credits

Computer Science Final Year Project by **Azrul Gani Bin Mohamed Azhari**, UOW Malaysia KDU Penang University College. Supervised by **Prof. Dr. J. Joshua Thomas**, acknowledged for guidance during the project.
