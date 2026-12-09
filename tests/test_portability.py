import contextlib
import csv
import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import app_paths
import image_io
import numpy as np
import denomination_side_detector
import evaluate_batch_dual
import evaluate_batch_dual_rm100_back
import evaluate_batch_dual_rm100_front
import ocr_module
import ocr_runtime
import reference_dual
import reference_dual_back
import reference_dual_rm100
import reference_dual_rm100_back


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        environment = patch.dict(os.environ, {"RINGGIT_DATASET_ROOT": str(self.root)})
        environment.start()
        self.addCleanup(environment.stop)

    def image(self, group, label="genuine"):
        folder = self.root / group / "train" / label
        folder.mkdir(parents=True, exist_ok=True)
        sample = folder / "reference_p.PNG"
        sample.touch()
        return sample

    def test_canonical_groups(self):
        for group in app_paths.GROUPS:
            with self.subTest(group=group):
                sample = self.image(group)
                self.assertEqual(app_paths.require_references(group, "train", "genuine"), [str(sample)])

    def test_legacy_groups(self):
        for group, aliases in app_paths.GROUPS.items():
            for alias in aliases[1:]:
                with self.subTest(alias=alias):
                    sample = self.image(alias)
                    self.assertEqual(app_paths.require_references(group, "train", "genuine"), [str(sample)])
                    sample.unlink()
                    sample.parent.rmdir()
                    sample.parent.parent.rmdir()
                    sample.parent.parent.parent.rmdir()

    def test_case_sensitive_lookup(self):
        self.image("rm50_front")
        # Only actual directory spelling, not Path.exists() case-folding, selects an alias.
        with self.assertRaisesRegex(RuntimeError, "Missing reference folder"):
            app_paths.require_references("RM50_FRONT", "train", "genuine")

    def test_canonical_precedes_legacy(self):
        legacy = self.image("RM 100_FRONT")
        canonical = self.image("RM100_FRONT")
        self.assertNotEqual(legacy, canonical)
        self.assertEqual(app_paths.require_references("RM100_FRONT", "train", "genuine"), [str(canonical)])

    def test_missing_folders_block_detector_and_all_verifiers(self):
        with self.assertRaisesRegex(RuntimeError, "Missing reference folder.*RINGGIT_DATASET_ROOT"):
            denomination_side_detector.detect_denomination_and_side("unused.png")
        verifiers = (
            ("RM50_FRONT", reference_dual.verify_dual),
            ("RM50_BACK", reference_dual_back.verify_dual_back),
            ("RM100_FRONT", reference_dual_rm100.verify_dual),
            ("RM100_BACK", reference_dual_rm100_back.verify_dual_back),
        )
        for group, verify in verifiers:
            with self.subTest(group=group):
                self.image(group)
                with self.assertRaisesRegex(RuntimeError, group + " train/counterfeit"):
                    verify("unused.png")

    def test_folder_with_no_processed_files(self):
        sample = self.image("RM50_FRONT")
        sample.rename(sample.with_name("raw.jpg"))
        sample.mkdir()
        with self.assertRaisesRegex(RuntimeError, r"No processed reference images \(\*_p\.png\)"):
            app_paths.require_references("RM50_FRONT", "train", "genuine")


class RuntimeTests(unittest.TestCase):
    def test_launch_import_from_other_working_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Path(directory) / "runtime"
            code = """
import os, sys
sys.path.insert(0, sys.argv[1])
before = os.getcwd()
import gui_app
assert os.getcwd() == before
assert gui_app.APP_ROOT.joinpath('gui_app.py').is_file()
"""
            subprocess.run([sys.executable, "-B", "-c", code, str(app_paths.APP_ROOT)],
                           cwd=directory, env={**os.environ, "RINGGIT_RUNTIME_DIR": str(runtime)}, check=True)
            self.assertFalse(runtime.exists())

    def test_desktop_launch_preserves_working_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            code = """
import os, sys, tkinter
sys.path.insert(0, sys.argv[1])
from gui_app import FakeNoteGUI
sys.argv[0] = os.path.join(sys.argv[1], "gui_app.py")
before = os.getcwd()
try:
    app = FakeNoteGUI()
except tkinter.TclError as exc:
    message = str(exc).lower()
    if "display" in message or "couldn't connect" in message:
        sys.exit(77)
    raise
try:
    app.update_idletasks()
    assert app.winfo_viewable()
    assert os.getcwd() == before
    app.after(1, app.quit)
    app.mainloop()
finally:
    app.destroy()
"""
            result = subprocess.run([sys.executable, "-B", "-", str(app_paths.APP_ROOT)],
                                    input=code, text=True, cwd=directory, check=False, timeout=20,
                                    env={**os.environ, "RINGGIT_RUNTIME_DIR": directory})
            if result.returncode == 77:
                self.skipTest("Tk desktop display unavailable")
            result.check_returncode()

    def test_write_roi_uses_runtime_and_preserves_baseline(self):
        baseline = app_paths.config_path("serial_roi.json")
        before = hashlib.sha256(baseline.read_bytes()).digest()
        with tempfile.TemporaryDirectory() as directory:
            runtime = Path(directory) / "absent"
            session = runtime / "sessions" / "test"
            with patch.multiple(app_paths, RUNTIME_ROOT=runtime, SESSION_DIR=session):
                self.assertEqual(app_paths.roi_path(), baseline)
                self.assertFalse(runtime.exists())
                app_paths.save_roi({"pad": 0.25})
                self.assertEqual(app_paths.roi_path(), runtime / "serial_roi.json")
                self.assertEqual(ocr_module.load_roi_cfg(), {"pad": 0.25})
            self.assertEqual(hashlib.sha256(baseline.read_bytes()).digest(), before)


class OCRTests(unittest.TestCase):
    def setUp(self):
        ocr_runtime._validate.cache_clear()
        self.addCleanup(ocr_runtime._validate.cache_clear)

    def test_executable_override_and_path(self):
        for environment, expected in (({}, "tesseract"),
                                      ({"RINGGIT_TESSERACT_CMD": "/my dir/tesseract"}, "/my dir/tesseract")):
            with self.subTest(override=environment):
                with patch.dict(os.environ, environment, clear=True), \
                        patch.object(ocr_runtime.shutil, "which", return_value="/bin/tesseract") as which, \
                        patch.object(ocr_runtime, "_validate") as validate:
                    self.assertEqual(ocr_runtime.tesseract_executable(), "/bin/tesseract")
                    which.assert_called_once_with(expected)
                    validate.assert_called_once_with("/bin/tesseract", None)

    def test_missing_tesseract_and_language(self):
        with patch.object(ocr_runtime.shutil, "which", return_value=None):
            with self.assertRaisesRegex(ocr_runtime.OCRUnavailable, "RINGGIT_TESSERACT_CMD"):
                ocr_runtime.tesseract_executable()
        result = subprocess.CompletedProcess([], 0, stdout="List of available languages:\nosd\n")
        with patch.object(ocr_runtime.shutil, "which", return_value="/bin/tesseract"), \
                patch.object(ocr_runtime.subprocess, "run", return_value=result):
            with self.assertRaisesRegex(ocr_runtime.OCRUnavailable, "eng.traineddata"):
                ocr_runtime.tesseract_executable()

    def test_ocr_failure_does_not_return_a_back_verdict(self):
        best = {"score": 70.0, "ref": "unused", "orb": 70.0, "ssim": 70.0}
        for module in (reference_dual_back, reference_dual_rm100_back):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as directory, \
                    patch.multiple(module, require_references=lambda *_: ["unused"],
                                   best_match_against_refs=lambda *_args, **_kwargs: best, DEBUG_DIR=directory), \
                    patch.object(module, "read_serial", side_effect=ocr_runtime.OCRUnavailable("Tesseract unavailable")):
                with self.assertRaisesRegex(ocr_runtime.OCRUnavailable, "Tesseract unavailable"):
                    module.verify_dual_back("unused", original_path="unused")

    def test_missing_optional_paddle_reports_error_only_when_requested(self):
        ocr_module._paddle_engine.cache_clear()
        with patch.dict(sys.modules, {"paddleocr": None}):
            with self.assertRaisesRegex(ocr_runtime.OCRUnavailable, "Optional PaddleOCR is unavailable"):
                ocr_module._paddle_engine()


class ImageIOTests(unittest.TestCase):
    def test_unicode_windows_codec_path(self):
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "référence_图.png"
            image = np.arange(144, dtype=np.uint8).reshape(6, 8, 3)
            with patch.object(image_io.sys, "platform", "win32"):
                self.assertTrue(image_io.write_image(image_path, image))
                np.testing.assert_array_equal(image_io.read_image(image_path), image)
                self.assertIsNone(image_io.read_image(image_path.with_name("missing.png")))


class ResearchUtilityTests(unittest.TestCase):
    def test_batch_writes_rows_to_runtime_location(self):
        for module in (evaluate_batch_dual, evaluate_batch_dual_rm100_back, evaluate_batch_dual_rm100_front):
            with self.subTest(module=module.__name__), tempfile.TemporaryDirectory() as directory:
                report = Path(directory) / "research" / "results.csv"
                with patch.multiple(module, require_references=lambda *_: ["input_p.png"],
                                    verify_dual=lambda _: {"final": "SUSPICIOUS", "margin": 0.0},
                                    OUT_CSV=report), contextlib.redirect_stdout(io.StringIO()):
                    module.main()
                with report.open(newline="") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual([row["ground_truth"] for row in rows], ["GENUINE", "COUNTERFEIT"])
