# Architecture

The application is a local Python desktop workflow. `gui_app.py` owns upload, preview, automatic routing, the Verify action, ROI calibration, and presentation of the result. The app uses local reference images and the Tesseract executable during normal verification.

~~~mermaid
flowchart TD
    GUI["Tkinter GUI"] --> P["Image upload and preprocessing"]
    P --> Q["ORB and aligned SSIM against genuine routing references"]
    Q --> D["Automatic denomination and side detector"]
    D -->|"Accepted RM50 or RM100 group"| V["Selected front or back verifier"]
    D -->|"Reference error"| X["Error dialog without a verdict"]
    D -->|"Weak or ambiguous"| U["Unsupported input notice"]
    V -->|"Reference error"| X
    V --> M["ORB and aligned SSIM against both reference classes"]
    M -->|"Best genuine and counterfeit scores for verification"| F["Visual decision fusion"]
    F -->|"Front"| R["Verdict and diagnostics in GUI"]
    F -->|"Back"| O["Serial OCR on original photo"]
    O --> T["Tesseract CLI"]
    T -->|"Execution failure"| X
    T -->|"OCR completed"| S["Confidence-gated serial override"]
    S --> R
    A["Path configuration"] --> REF["Private reference groups"]
    REF --> Q
    REF --> V
    A --> CFG["Shipped settings and local ROI override"]
    CFG --> V
    CFG --> O
    A --> OUT["Writable session diagnostics"]
    P --> OUT
    M --> OUT
    O --> OUT
~~~

| Component | Responsibility |
| --- | --- |
| [GUI](../gui_app.py) | Preprocesses a selected image and enables verification after routing accepts it. Sends the original photo to the back-side verifier for OCR. |
| [Denomination and side detector](../denomination_side_detector.py) | Ranks four groups against genuine training references. The GUI applies a weak or ambiguous score gate. |
| [Front RM50](../reference_dual.py) and [front RM100](../reference_dual_rm100.py) | Compare against genuine and counterfeit training references for the selected group and return the visual verdict in the GUI. |
| [Back RM50](../reference_dual_back.py) and [back RM100](../reference_dual_rm100_back.py) | Apply visual verification and evaluate serial evidence when passed the original photo. |
| [ORB](../orb_module.py), [alignment](../align_module.py), and [SSIM](../ssim_module.py) | Supply visual scores, quality diagnostics, and debug images. |
| [Serial OCR](../ocr_module.py) and [OCR runtime](../ocr_runtime.py) | Extract serial evidence and discover, validate, and invoke the Tesseract executable. |
| [Paths](../app_paths.py) and [image I/O](../image_io.py) | Resolve source, dataset, and runtime paths, and handle image file access. |

The detector requires genuine training images for all four groups before scoring. The selected verifier then requires both genuine and counterfeit references. Missing references and required OCR execution failures surface as errors. `SUSPICIOUS` is a scored outcome for ambiguous evidence.

The source directory anchors shipped configuration. Session artifacts and the user ROI override live in writable runtime storage. The override takes precedence over the shipped ROI file. The [setup guide](../SETUP.md) lists the default locations and research utility entry points. See [methodology](methodology.md) for the scoring and serial rules.
