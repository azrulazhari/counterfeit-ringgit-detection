# Development setup

The desktop app verifies RM50 and RM100 front and back images using locally supplied reference sets. The repository contains code and baseline configuration. You supply the reference images.

## Python and desktop prerequisites

- Start with 64-bit Python 3.10. Use a Python installation built with Tcl/Tk and a graphical desktop session. Run `python -m tkinter` to check that a test window opens. Linux distributions may ship Tkinter separately (for example, `python3-tk` on Debian/Ubuntu). On Windows, select Tcl/Tk in the Python installer. On macOS, use a Python build with working Tk or install matching Tk support for your Python.
- From the project directory, create a virtual environment with `python -m venv .venv`. On macOS or Linux, activate it with `source .venv/bin/activate`. On Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` or invoke `.\.venv\Scripts\python.exe` directly. Run `python -m pip install -r requirements.txt` and `python -m pip check`. The requirements use one OpenCV provider. A native wheel and the platform's graphical libraries are required.
- Install the **Tesseract executable** and English language data. For example, use Homebrew's Tesseract package on macOS or your Linux distribution's Tesseract and English language packages. On Windows, install a local Tesseract build and add its executable directory to PATH or set `RINGGIT_TESSERACT_CMD` to the full path of `tesseract.exe`. Check `tesseract --version` and `tesseract --list-langs`. The list must include `eng`. If needed, set `TESSDATA_PREFIX` to the directory containing `eng.traineddata`. Tesseract is required when verifying back-side uploads.
- **PaddleOCR is optional.** The GUI's serial verification uses Tesseract. The legacy `read_right_with_paddle` helper initializes PaddleOCR only if called. It requires a compatible PaddleOCR and PaddlePaddle installation plus accessible models. Install those in a separate environment if they introduce a second OpenCV provider. Missing or unusable PaddleOCR raises an error when that helper is invoked.

## Private reference data

Set `RINGGIT_DATASET_ROOT` to the absolute path of the directory containing the groups below. If unset, the app looks for `dataset_split/` beside the source. On macOS or Linux use `export RINGGIT_DATASET_ROOT="/path/to/private/references"`. In PowerShell use `$env:RINGGIT_DATASET_ROOT = 'C:\path\to\private\references'`.

| Canonical group | Accepted legacy aliases |
|---|---|
| `RM50_FRONT` | `Rm50_FRONT` |
| `RM50_BACK` | None |
| `RM100_FRONT` | `RM 100_FRONT` |
| `RM100_BACK` | `RM 100_Back`, `RM100_Back` |

Use the spelling shown. A canonical group takes precedence when both names exist. Each group needs `train/genuine/` and `train/counterfeit/` with readable preprocessed `*_p.png` files. Test and batch workflows use `test/genuine/` and `test/counterfeit/`. The app looks across all four genuine training groups for automatic detection. Supply authorized reference data locally and keep it outside the repository.

## Launch and runtime storage

Run `python gui_app.py` from the source directory or pass the absolute path to `gui_app.py` from another working directory. Run the automated checks with `python -m unittest discover -s tests -v` from the source directory.

Set `RINGGIT_RUNTIME_DIR` before launch to use a different writable directory. Defaults are `~/Library/Application Support/ringgit-detector` on macOS, `%LOCALAPPDATA%\ringgit-detector` on Windows, and `$XDG_DATA_HOME/ringgit-detector` or `~/.local/share/ringgit-detector` on Linux. Upload and debug files are created on demand under `sessions/` and can contain private imagery or serial text. Delete unneeded session folders after closing the app. ROI calibration saves `serial_roi.json` in the runtime root. Removing that override restores the shipped baseline. Back-side threshold files are optional and their absence uses the existing defaults.

## Research utilities

- `evaluate_batch_dual.py`, `evaluate_batch_dual_rm100_front.py`, and `evaluate_batch_dual_rm100_back.py` use the shared reference paths and save CSVs under runtime `research/`. The back batch script runs visual verification without the original photo and does not exercise serial OCR.
- `calibrate_dual.py` and `calibrate_dual_rm100_front.py` use the corresponding training groups. Their JSON files go to runtime `research/` for review. They do not update the shipped thresholds.
- `preprocess_split.py GROUP` stages processed images under the current runtime session's `prepared-references/` folder. `preprocess_rm50_back.py` stages RM50 back using its existing preprocessing. Review staged images before transferring them into a reference set. These tools do not write into the source dataset.
- `roi_picker_serial.py IMAGE` accepts a local back-side photo and saves the same runtime ROI override as the GUI.
- The older template workflows (`preprocessing.py`, `extract_features.py`, `evaluate_batch.py`, `reference_fusion.py`, and `tune_thresholds.py`) retain their historical folder assumptions and are unsupported for a clean checkout. Standalone sample demos in individual modules may also require historical inputs. Their implementation is retained for reference.

`evaluate_batch_ref.py` is an older RM50 back verifier with its own historical rules. The GUI does not use it.
