# Testing and evaluation

## Automated portability tests

Run from the project directory in the configured environment:

~~~sh
python -m unittest discover -s tests -v
~~~

**Phase 3 result: 15 tests passed** in a clean **Python 3.10.19** environment. Coverage includes canonical and legacy dataset names, exact case handling, missing references, launching from another working directory, runtime creation, baseline configuration preservation, Tesseract discovery and error handling, and unavailable optional OCR. A simulated Windows Unicode image-path test exercises that code path.

The Tk GUI launched and ran its event loop on **macOS 15.5 Apple Silicon**. **Tesseract 5.5.2** and English language data were verified there. Native Windows and Linux execution and native PaddleOCR inference remain unverified.

## Continuous integration

The [CI workflow](../.github/workflows/ci.yml) is configured for Python 3.10 on Ubuntu. It installs the requirements, runs `pip check`, compiles the source, and runs the automated suite under Xvfb. The Tk launch test uses that virtual display. The workflow also checks that Tesseract and English language data are available. Missing-dependency and OCR-failure unit tests use simulated failure conditions.

The four original-versus-portfolio regression checks require authorized private references and run locally. A CI run covers the automated test suite and system dependency checks. Native desktop behavior and independent evaluation require separate verification.

## Local regression against the original implementation

The portfolio and original code were compared with one authorized private image per group, the same dependency stack, and read-only access to the original reference data. Generated artifacts went to temporary storage. The checks matched automatic routing, visual scores, verdicts, and applicable OCR output for the selected cases.

| Path | Verification checked | Result |
| --- | --- | --- |
| RM50 front | Visual only | Matched original |
| RM50 back | Visual and Tesseract serial OCR | Matched original |
| RM100 front | Visual only | Matched original |
| RM100 back | Visual and Tesseract serial OCR | Matched original |

These four checks establish behavioral agreement on selected inputs. They do not estimate classification accuracy or performance on new notes. The historical train/test split contains exact duplicates across the boundary, so historical classification accuracy figures are withheld. The existing RM100 back batch script also omits the original photo argument and therefore measures visual verification alone.

## Proposed independent evaluation

1. **Create a note-level holdout.** Assign each physical note to exactly one partition and group both sides, repeat captures, crops, and processed variants. Use hashes and provenance to screen for leakage. Keep the holdout out of reference selection and threshold tuning.
2. **Design a representative collection.** Record the number of independent notes and images by denomination, side, label, capture device, lighting, condition, and viewpoint. Use authorized reference and test material with documented ground truth.
3. **Separate routing, verification, and OCR.** Report denomination and side routing independently. Compare visual-only and OCR-enabled verification on the same back-side inputs. Run the end-to-end workflow with the original photo and record missing dependencies, unreadable serials, and OCR failures separately.
4. **Report outcomes and uncertainty.** Publish sample counts and confusion matrices by group. Report false accepts, false rejects, suspicious outcomes, and processing failures with explicit denominators. Use note-level uncertainty estimates where the sample supports them, and avoid combining multiple photos of the same note as independent observations.
5. **Record the run conditions.** Save the split protocol, threshold and ROI configuration, software versions, and commands. Share aggregate results and cleared artifacts according to the [dataset restrictions](dataset.md).
