import os
import json
from app_paths import APP_ROOT, SESSION_DIR, roi_path, save_roi
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

import cv2
from image_io import read_image, write_image

from reference_dual import verify_dual                # FRONT verifier
from reference_dual_back import verify_dual_back      # BACK verifier
from reference_dual_rm100 import verify_dual as verify_dual_rm100
from reference_dual_rm100_back import verify_dual_back as verify_dual_back_rm100
from denomination_side_detector import detect_denomination_and_side


# ---------------- Preprocessing ----------------
TARGET_WIDTH = 900
GAUSSIAN_BLUR = (5, 5)
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)
UNSUPPORTED_BEST_MIN = 35.0
UNSUPPORTED_GAP_MIN = 8.0
LOGO_CANDIDATES = [
    APP_ROOT / name for name in (
        "assets/uow_logo.png", "assets/uow_logo.jpg", "uow_logo.png", "uow_logo.jpg", "logo.png"
    )
]

def resize_keep_aspect(img, target_width=900):
    h, w = img.shape[:2]
    if w == 0:
        return img
    scale = target_width / float(w)
    return cv2.resize(img, (target_width, int(h * scale)), interpolation=cv2.INTER_AREA)

def preprocess_bgr_to_gray(bgr_img):
    img = resize_keep_aspect(bgr_img, TARGET_WIDTH)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, GAUSSIAN_BLUR, 0)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_TILE)
    return clahe.apply(blur)

def preprocess_file_to_png(input_path, output_path):
    bgr = read_image(input_path)
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {input_path}")
    out = preprocess_bgr_to_gray(bgr)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    if not write_image(output_path, out):
        raise OSError(f"Cannot write processed upload: {output_path}")
    return output_path


# ---------------- GUI ----------------
class FakeNoteGUI(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("RM Fake Note Detector")
        self.geometry("1400x860")

        self.selected_path = None
        self.preprocessed_path = None

        # Auto detected side
        self.detected_denom = None
        self.detected_side = None
        self.front_score = None
        self.back_score = None
        self.denom_scores = {}

        # Layout (single main panel)
        right = tk.Frame(self, padx=10, pady=10, bg="#d9eff6")
        right.pack(fill=tk.BOTH, expand=True)

        # Hidden status labels (internal state only).
        self.path_label = tk.Label(right, text="No image selected", wraplength=280, justify="left")
        self.side_label = tk.Label(right, text="-", font=("Arial", 14, "bold"))
        self.denom_label = tk.Label(right, text="-", font=("Arial", 14, "bold"))
        self.result_big = tk.Label(right, text="-", font=("Arial", 20, "bold"))
        self.details_text = None

        # Header row: logo at top-left + centered title.
        self._logo_img_ref = None
        header_row = tk.Frame(right, bg="#d9eff6")
        header_row.pack(fill=tk.X, pady=(0, 8))
        header_row.grid_columnconfigure(0, weight=0)
        header_row.grid_columnconfigure(1, weight=1)
        header_row.grid_columnconfigure(2, weight=0)
        logo_w = 1
        logo_img = self._load_logo_image()
        if logo_img is not None:
            logo_lbl = tk.Label(header_row, image=logo_img, bg="#d9eff6")
            logo_lbl.grid(row=0, column=0, sticky="w")
            logo_w = logo_img.width()
            self._logo_img_ref = logo_img
        else:
            tk.Frame(header_row, width=1, bg="#d9eff6").grid(row=0, column=0, sticky="w")
        tk.Label(
            header_row,
            text="RM 50 & RM 100 DETECTION SYSTEM",
            font=("Arial", 20, "bold"),
            fg="#0b2b8a",
            bg="#d9eff6"
        ).grid(row=0, column=1, sticky="n")
        # Symmetric spacer so title stays visually centered even with left logo.
        tk.Frame(header_row, width=logo_w, bg="#d9eff6").grid(row=0, column=2, sticky="e")

        # Elevated result box (main output of whole process).
        result_box = tk.Frame(right, bg="#ffffff", bd=3, relief=tk.RAISED, padx=24, pady=8)
        result_box.pack(anchor="center", pady=(0, 10))
        self.result_banner = tk.Label(
            result_box,
            text="RESULT: -",
            font=("Arial", 18, "bold"),
            fg="#0a7d24",
            bg="#ffffff"
        )
        self.result_banner.pack()

        # Main preview area
        tk.Label(right, text="Banknote Preview", font=("Arial", 14, "bold"), fg="#0b2b8a", bg="#d9eff6").pack(anchor="w")
        self.panel_main = self._make_image_panel(right, "Uploded Image", title_color="#ffffff")
        self.panel_main.pack(fill=tk.X, expand=False, pady=(2, 8))

        # Controls between preview and feature analysis
        control_frame = tk.Frame(right, bg="#d9eff6")
        control_frame.pack(fill=tk.X, pady=(2, 8))
        control_inner = tk.Frame(control_frame, bg="#d9eff6")
        control_inner.pack(anchor="center")
        self.btn_upload = tk.Button(control_inner, text="Upload Image", width=18, command=self.upload_image)
        self.btn_upload.pack(side=tk.LEFT, padx=(0, 8))
        self.btn_verify = tk.Button(control_inner, text="Verify", width=18, command=self.verify, state=tk.DISABLED)
        self.btn_verify.pack(side=tk.LEFT, padx=(0, 0))
        # Keep button instance for compatibility, but do not show in UI.
        self.btn_calibrate = tk.Button(control_frame, text="Calibrate Serial ROI (Back)", width=24, command=self.calibrate_roi)

        # Feature cards area (scrollable, example-like)
        tk.Label(right, text="Feature Analysis", font=("Arial", 14, "bold"), fg="#0b2b8a", bg="#d9eff6").pack(anchor="w", pady=(4, 4))
        self.feature_canvas = tk.Canvas(right, bg="#d9eff6", highlightthickness=0, height=360)
        self.feature_scroll = tk.Scrollbar(right, orient="vertical", command=self.feature_canvas.yview)
        self.feature_canvas.configure(yscrollcommand=self.feature_scroll.set)
        self.feature_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.feature_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.feature_frame = tk.Frame(self.feature_canvas, bg="#d9eff6")
        self.feature_canvas_window = self.feature_canvas.create_window((0, 0), window=self.feature_frame, anchor="nw")

        def _on_feat_configure(_evt):
            self.feature_canvas.configure(scrollregion=self.feature_canvas.bbox("all"))
            self.feature_canvas.itemconfig(self.feature_canvas_window, width=self.feature_canvas.winfo_width())
        self.feature_frame.bind("<Configure>", _on_feat_configure)

        self._img_refs = {"main": None}
        self._feature_img_refs = []

    def _make_image_panel(self, parent, title, title_color="#0b2b8a"):
        frame = tk.Frame(parent, bd=2, relief=tk.GROOVE)
        tk.Label(frame, text=title, font=("Arial", 11, "bold"), fg=title_color).pack(anchor="w", padx=6, pady=(6, 2))
        label = tk.Label(frame)
        label.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        frame.image_label = label
        return frame

    def _load_logo_image(self):
        for p in LOGO_CANDIDATES:
            if os.path.exists(p):
                img = Image.open(p)
                img.thumbnail((240, 120))
                return ImageTk.PhotoImage(img)
        return None

    def _show_app_notice(self, title, message, accent="#0b2b8a"):
        pop = tk.Toplevel(self)
        pop.title(title)
        pop.transient(self)
        pop.grab_set()
        pop.configure(bg="#d9eff6")
        pop.resizable(False, False)

        win_w, win_h = 540, 260
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        pos_x = max(0, (sw - win_w) // 2)
        pos_y = max(0, (sh - win_h) // 2)
        pop.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")

        card = tk.Frame(pop, bg="#ffffff", bd=2, relief=tk.RAISED)
        card.pack(fill=tk.BOTH, expand=True, padx=18, pady=18)

        tk.Label(card, text=title, font=("Arial", 15, "bold"), fg=accent, bg="#ffffff").pack(pady=(14, 8))
        tk.Label(
            card,
            text=message,
            font=("Arial", 13),
            fg="#202020",
            bg="#ffffff",
            justify="center",
            wraplength=470
        ).pack(pady=(0, 16), padx=18)

        btn = tk.Button(
            card,
            text="OK",
            width=12,
            font=("Arial", 12, "bold"),
            bg="#f2f2f2",
            fg="#111111",
            activebackground="#e6e6e6",
            activeforeground="#111111",
            relief=tk.RAISED,
            bd=2,
            command=pop.destroy,
        )
        btn.pack(pady=(0, 14))
        btn.focus_set()

        pop.bind("<Return>", lambda _e: pop.destroy())
        pop.bind("<KP_Enter>", lambda _e: pop.destroy())
        pop.bind("<Escape>", lambda _e: pop.destroy())
        self.wait_window(pop)

    def _set_panel_image(self, panel, img_path, key):
        if not img_path or not os.path.exists(img_path):
            panel.image_label.config(image="", text="(no image)")
            self._img_refs[key] = None
            return

        img = Image.open(img_path)
        img.thumbnail((900, 320))
        tk_img = ImageTk.PhotoImage(img)
        panel.image_label.config(image=tk_img)
        self._img_refs[key] = tk_img

    def _write_details(self, text):
        if self.details_text is None:
            return
        self.details_text.delete("1.0", tk.END)
        self.details_text.insert(tk.END, text)

    def _get_calibrated_serial_roi_images(self):
        """
        Build preview crops from calibrated ROI config (config/serial_roi.json).
        This is for GUI display only; detection logic remains unchanged.
        """
        if not self.selected_path or not os.path.exists(self.selected_path):
            return None, None

        cfg_path = roi_path()
        if not os.path.exists(cfg_path):
            return None, None

        try:
            with open(cfg_path, "r") as f:
                cfg = json.load(f)
            if "top" not in cfg or "right" not in cfg:
                return None, None

            img = read_image(self.selected_path)
            if img is None:
                return None, None
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape[:2]

            def crop_rel_local(roi, pad):
                x = int(float(roi["x"]) * w)
                y = int(float(roi["y"]) * h)
                rw = int(float(roi["w"]) * w)
                rh = int(float(roi["h"]) * h)
                px = int(pad * w)
                py = int(pad * h)
                x -= px
                y -= py
                rw += 2 * px
                rh += 2 * py
                x = max(0, min(x, w - 1))
                y = max(0, min(y, h - 1))
                rw = max(1, min(rw, w - x))
                rh = max(1, min(rh, h - y))
                return gray[y:y+rh, x:x+rw]

            pad = float(cfg.get("pad", 0.03))
            top_crop = crop_rel_local(cfg["top"], pad)
            right_crop = crop_rel_local(cfg["right"], max(pad, 0.02))

            os.makedirs(SESSION_DIR / "gui", exist_ok=True)
            top_path = os.path.join(SESSION_DIR, "gui", "roi_top_preview.png")
            right_path = os.path.join(SESSION_DIR, "gui", "roi_right_preview.png")
            write_image(top_path, top_crop)
            write_image(right_path, right_crop)
            return top_path, right_path
        except Exception:
            return None, None

    def _render_feature_cards(self, cards):
        for w in self.feature_frame.winfo_children():
            w.destroy()
        self._feature_img_refs = []

        cols = 3
        for i, card in enumerate(cards):
            r = i // cols
            c = i % cols
            box = tk.Frame(self.feature_frame, bd=1, relief=tk.SOLID, bg="#a9d9e8", padx=10, pady=8, width=430, height=270)
            box.grid(row=r, column=c, padx=6, pady=6, sticky="nsew")
            box.grid_propagate(False)
            self.feature_frame.grid_columnconfigure(c, weight=1)

            tk.Label(box, text=card["title"], font=("Arial", 14, "bold"), fg="#0b2b8a", bg="#a9d9e8").pack(anchor="center")
            if card.get("img_path") and os.path.exists(card["img_path"]):
                img = Image.open(card["img_path"])
                img.thumbnail((300, 175))
                tk_img = ImageTk.PhotoImage(img)
                lbl = tk.Label(box, image=tk_img, bg="#a9d9e8")
                lbl.pack(anchor="center", pady=(4, 6))
                self._feature_img_refs.append(tk_img)
            if card.get("show_value", True):
                tk.Label(
                    box,
                    text=card.get("value", ""),
                    font=("Arial", 13, "bold" if card.get("value_bold", False) else "normal"),
                    fg=card.get("value_color", "#000000"),
                    bg="#a9d9e8",
                    wraplength=340,
                    justify="center"
                ).pack(anchor="center", pady=(4, 6))

    def _build_feature_cards(self, res, side):
        cards = []
        margin = float(res.get("margin", 0.0))
        best_gen = res.get("best_gen", {}) or {}
        img_orb = best_gen.get("debug_orb")
        img_ssim = best_gen.get("debug_ssim")

        def _first_existing(paths):
            for p in paths:
                if p and os.path.exists(p):
                    return p
            return None

        cards.append({
            "title": "Best ORB Match",
            "value": "",
            "status": "PASS" if img_orb else "FAIL",
            "img_path": img_orb,
            "show_value": False,
        })
        cards.append({
            "title": "Best SSIM Diff",
            "value": "",
            "status": "PASS" if img_ssim else "FAIL",
            "img_path": img_ssim,
            "show_value": False,
        })
        cards.append({
            "title": "Visual Margin",
            "value": f"Visual margin\nGEN-FAK = {margin:.2f}",
            "status": "PASS" if abs(margin) >= 3.0 else "FAIL",
        })
        cards.append({
            "title": "Detected Side",
            "value": f"{self.detected_side}\nFrontScore={self.front_score:.2f}  BackScore={self.back_score:.2f}",
            "status": "PASS",
        })
        cards.append({
            "title": "Detected Denomination",
            "value": f"{self.detected_denom}",
            "status": "PASS",
        })

        if side == "BACK":
            top = (res.get("top_serial_display", "") or "").strip()
            right = (res.get("right_serial_display", "") or "").strip()
            anomaly = bool(res.get("serial_anomaly", False))
            fmt_bad = bool(res.get("serial_format_invalid", False))
            raw_right = (res.get("right_serial_display_raw", "") or "").strip()
            mismatch_text = "Mismatch flagged" if anomaly else "No mismatch flagged"
            format_text = "Format anomaly flagged" if fmt_bad else "No format anomaly flagged"
            cal_top_img, cal_right_img = self._get_calibrated_serial_roi_images()
            top_img = _first_existing([
                cal_top_img,
                os.path.join(SESSION_DIR, "debug_ocr", "roi_top_raw.png"),
            ])
            right_img = _first_existing([
                cal_right_img,
                os.path.join(SESSION_DIR, "debug_ocr", "right_auto_strip.png"),
                os.path.join(SESSION_DIR, "debug_ocr", "roi_right_band.png"),
                os.path.join(SESSION_DIR, "debug_ocr", "roi_right_raw.png"),
            ])
            cards.extend([
                {
                    "title": "Horizontal Serial",
                    "value": top if top else "Not detected",
                    "status": "PASS" if top else "FAIL",
                    "img_path": top_img,
                },
                {
                    "title": "Vertical Serial",
                    "value": right if right else "Not detected",
                    "status": "PASS" if right else "FAIL",
                    "img_path": right_img,
                },
                {
                    "title": "Mismatch Check",
                    "value": mismatch_text if top and raw_right else "Serial pair unavailable",
                    "value_color": "#c21f1f" if anomaly else "#333333",
                    "value_bold": True,
                    "status": "FAIL" if anomaly else "",
                },
                {
                    "title": "Format Check",
                    "value": format_text if top or raw_right else "Serial unavailable",
                    "value_color": "#c21f1f" if fmt_bad else "#333333",
                    "value_bold": True,
                    "status": "FAIL" if fmt_bad else "",
                },
            ])
        else:
            cards.extend([
                {"title": "Serial OCR", "value": "N/A (Front)", "status": "PASS"},
            ])
        return cards

    def _looks_like_supported_rm(self, scores):
        if not scores:
            return False
        rm50 = max(float(scores.get("RM50_FRONT", 0.0)), float(scores.get("RM50_BACK", 0.0)))
        rm100 = max(float(scores.get("RM100_FRONT", 0.0)), float(scores.get("RM100_BACK", 0.0)))
        best = max(rm50, rm100)
        gap = abs(rm50 - rm100)
        # Unsupported if both RM families look weak/ambiguous.
        if best < UNSUPPORTED_BEST_MIN:
            return False
        if best < 50.0 and gap < UNSUPPORTED_GAP_MIN:
            return False
        return True

    def upload_image(self):
        path = filedialog.askopenfilename(
            title="Select banknote image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp")]
        )
        if not path:
            return

        self.result_big.config(text="-")
        self.result_banner.config(text="RESULT: -")
        self._render_feature_cards([])
        self.selected_path = path
        self.path_label.config(text=path)

        # Preprocess and preview
        try:
            os.makedirs(SESSION_DIR / "gui", exist_ok=True)
            self.preprocessed_path = str(SESSION_DIR / "gui" / "user_input_p.png")
            preprocess_file_to_png(self.selected_path, self.preprocessed_path)
            self._set_panel_image(self.panel_main, self.preprocessed_path, "main")
        except Exception as e:
            messagebox.showerror("Error", str(e))
            self.btn_verify.config(state=tk.DISABLED)
            return

        # Auto detect denomination + side
        try:
            denom, side, scores = detect_denomination_and_side(self.preprocessed_path)
            self.detected_denom = denom
            self.detected_side = side
            self.denom_scores = scores or {}
            if denom == "RM50":
                self.front_score = float(self.denom_scores.get("RM50_FRONT", 0.0))
                self.back_score = float(self.denom_scores.get("RM50_BACK", 0.0))
            else:
                self.front_score = float(self.denom_scores.get("RM100_FRONT", 0.0))
                self.back_score = float(self.denom_scores.get("RM100_BACK", 0.0))

            if not self._looks_like_supported_rm(self.denom_scores):
                self.detected_denom = None
                self.detected_side = None
                self.front_score = 0.0
                self.back_score = 0.0
                self.side_label.config(text="-")
                self.denom_label.config(text="-")
                self.btn_verify.config(state=tk.DISABLED)
                self._show_app_notice(
                    "Unsupported Currency",
                    "Currently this system only reads RM50 and RM100 notes.\n"
                    "Support for more currencies will be added in future upgrades.",
                    accent="#8a1c1c"
                )
                self._write_details(
                    "Image loaded.\n"
                    "Currency not supported by current model.\n"
                    "Currently supported: RM50 and RM100 only.\n"
                )
                return

            self.side_label.config(text=side)
            self.denom_label.config(text=denom)
        except Exception as e:
            messagebox.showerror("Denomination/Side detection error", str(e))
            self.detected_denom = None
            self.detected_side = None
            self.side_label.config(text="-")
            self.denom_label.config(text="-")
            self.btn_verify.config(state=tk.DISABLED)
            return

        # Enable Verify always after detection
        self.btn_verify.config(state=tk.NORMAL)

        # Auto ROI calibration popup for BACK notes
        if self.detected_side == "BACK":
            self._show_app_notice("Back Note Detected", "Back note detected. ROI calibration will open now.", accent="#0b2b8a")
            # Delay launch slightly so the info dialog fully closes first (macOS UI behavior).
            self.after(120, self.calibrate_roi)
            self._write_details(
                "Image loaded.\n"
                f"Auto-detected DENOMINATION = {self.detected_denom}\n"
                f"Auto-detected SIDE = BACK\n"
                f"FrontScore={self.front_score:.2f}  BackScore={self.back_score:.2f}\n\n"
                "ROI calibration popup opened automatically for BACK note.\n"
                "After calibration, click Verify.\n"
            )
        else:
            self._write_details(
                "Image loaded.\n"
                f"Auto-detected DENOMINATION = {self.detected_denom}\n"
                f"Auto-detected SIDE = FRONT\n"
                f"FrontScore={self.front_score:.2f}  BackScore={self.back_score:.2f}\n\n"
                "Click Verify.\n"
            )

    def calibrate_roi(self):
        if self.detected_side != "BACK":
            messagebox.showinfo("Info", "ROI calibration is only needed for BACK notes.")
            return
        if not self.selected_path or not os.path.exists(self.selected_path):
            messagebox.showinfo("Info", "Upload a BACK image first.")
            return
        self._open_roi_picker_in_app()

    def _open_roi_picker_in_app(self):
        try:
            src = read_image(self.selected_path)
            if src is None:
                raise FileNotFoundError(f"Cannot read image: {self.selected_path}")
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return

        h0, w0 = src.shape[:2]
        max_w, max_h = 1200, 760
        scale = min(1.0, max_w / float(w0), max_h / float(h0))
        disp_w, disp_h = int(w0 * scale), int(h0 * scale)
        disp_bgr = cv2.resize(src, (disp_w, disp_h), interpolation=cv2.INTER_AREA) if scale < 1.0 else src
        disp_gray = cv2.cvtColor(disp_bgr, cv2.COLOR_BGR2GRAY)
        disp_rgb = cv2.cvtColor(disp_bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(disp_rgb)
        tk_img = ImageTk.PhotoImage(pil)

        top = tk.Toplevel(self)
        top.title("ROI Calibration (Back Note)")
        top.transient(self)
        top.grab_set()
        top.configure(bg="#f2f8fb")

        # Center popup on screen.
        win_w, win_h = disp_w + 40, disp_h + 120
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        pos_x = max(0, (sw - win_w) // 2)
        pos_y = max(0, (sh - win_h) // 2)
        top.geometry(f"{win_w}x{win_h}+{pos_x}+{pos_y}")

        stage_var = tk.StringVar(value="Draw TOP (horizontal) serial ROI")
        tk.Label(top, textvariable=stage_var, font=("Arial", 12, "bold"), bg="#f2f8fb", fg="#0b2b8a").pack(pady=(8, 4))

        canvas = tk.Canvas(top, width=disp_w, height=disp_h, cursor="cross")
        canvas.pack(padx=10, pady=4)
        canvas.create_image(0, 0, anchor="nw", image=tk_img)
        canvas.image = tk_img

        help_lbl = tk.Label(
            top,
            text="Drag TOP(red), then RIGHT(blue). Enter=Save, Esc=Close, 1=Edit TOP, 2=Edit RIGHT, Backspace=Undo last.",
            bg="#f2f8fb",
            fg="#333333"
        )
        help_lbl.pack(pady=(2, 6))

        state = {
            "stage": "top",
            "start": None,
            "rect_live": None,
            "top_rect": None,
            "right_rect": None,
            "top_outline": None,
            "right_outline": None,
        }

        def _norm_rect(x0, y0, x1, y1):
            xa, xb = sorted((max(0, min(disp_w - 1, x0)), max(0, min(disp_w - 1, x1))))
            ya, yb = sorted((max(0, min(disp_h - 1, y0)), max(0, min(disp_h - 1, y1))))
            return (xa, ya, xb, yb)

        def on_press(evt):
            state["start"] = (evt.x, evt.y)
            if state["rect_live"] is not None:
                canvas.delete(state["rect_live"])
                state["rect_live"] = None

        def on_drag(evt):
            if state["start"] is None:
                return
            x0, y0 = state["start"]
            x1, y1 = evt.x, evt.y
            if state["rect_live"] is not None:
                canvas.delete(state["rect_live"])
            color = "#ff2a2a" if state["stage"] == "top" else "#2a7fff"
            state["rect_live"] = canvas.create_rectangle(x0, y0, x1, y1, outline=color, width=2)

        def on_release(evt):
            if state["start"] is None:
                return
            x0, y0 = state["start"]
            x1, y1 = evt.x, evt.y
            xa, ya, xb, yb = _norm_rect(x0, y0, x1, y1)
            if (xb - xa) < 6 or (yb - ya) < 6:
                if state["rect_live"] is not None:
                    canvas.delete(state["rect_live"])
                    state["rect_live"] = None
                state["start"] = None
                return

            if state["stage"] == "top":
                state["top_rect"] = (xa, ya, xb, yb)
                if state["top_outline"] is not None:
                    canvas.delete(state["top_outline"])
                state["top_outline"] = canvas.create_rectangle(xa, ya, xb, yb, outline="#ff2a2a", width=2)
                if state["right_rect"] is None:
                    state["stage"] = "right"
                    stage_var.set("Draw RIGHT (vertical) serial ROI")
                else:
                    stage_var.set("TOP ROI updated. Press 2 to edit RIGHT or Enter to save.")
            else:
                state["right_rect"] = (xa, ya, xb, yb)
                if state["right_outline"] is not None:
                    canvas.delete(state["right_outline"])
                state["right_outline"] = canvas.create_rectangle(xa, ya, xb, yb, outline="#2a7fff", width=2)
                stage_var.set("ROIs selected. Press Enter to save.")

            if state["rect_live"] is not None:
                canvas.delete(state["rect_live"])
                state["rect_live"] = None
            state["start"] = None

        def on_save():
            if state["top_rect"] is None or state["right_rect"] is None:
                messagebox.showinfo("Info", "Draw TOP and RIGHT ROIs first, then press Enter.", parent=top)
                return
            try:
                t = state["top_rect"]
                r = state["right_rect"]

                def patch_quality_ok(rect):
                    xa, ya, xb, yb = rect
                    patch = disp_gray[ya:yb, xa:xb]
                    if patch.size == 0:
                        return False
                    std = float(patch.std())
                    edges = cv2.Canny(patch, 60, 160)
                    edge_ratio = float((edges > 0).sum()) / float(edges.size)
                    # Reject flat/blank regions that usually have no serial characters.
                    return (std >= 10.0) and (edge_ratio >= 0.012)

                if not patch_quality_ok(t):
                    messagebox.showwarning("ROI Too Blank", "Top ROI looks blank/flat. Select the serial text area.", parent=top)
                    return
                if not patch_quality_ok(r):
                    messagebox.showwarning("ROI Too Blank", "Right ROI looks blank/flat. Select the serial text area.", parent=top)
                    return

                def to_rel(rect):
                    xa, ya, xb, yb = rect
                    x = xa / float(disp_w)
                    y = ya / float(disp_h)
                    w = (xb - xa) / float(disp_w)
                    h = (yb - ya) / float(disp_h)
                    return {
                        "x": max(0.0, min(1.0, x)),
                        "y": max(0.0, min(1.0, y)),
                        "w": max(0.0, min(1.0, w)),
                        "h": max(0.0, min(1.0, h)),
                    }

                cfg = {
                    "top": to_rel(t),
                    "right": to_rel(r),
                    "pad": 0.03,
                    "meta": {
                        "original_size": [w0, h0],
                        "display_scale": scale
                    }
                }
                save_roi(cfg)
                top.destroy()
                messagebox.showinfo("Done", "ROI saved in local runtime storage.\nNow click Verify.")
            except Exception as e:
                messagebox.showerror("Error", str(e), parent=top)

        canvas.bind("<ButtonPress-1>", on_press)
        canvas.bind("<B1-Motion>", on_drag)
        canvas.bind("<ButtonRelease-1>", on_release)
        top.bind("<Return>", lambda _e: on_save())
        top.bind("<KP_Enter>", lambda _e: on_save())
        top.bind("<Escape>", lambda _e: top.destroy())
        top.bind("1", lambda _e: (state.__setitem__("stage", "top"), stage_var.set("Edit TOP (horizontal) serial ROI")))
        top.bind("2", lambda _e: (state.__setitem__("stage", "right"), stage_var.set("Edit RIGHT (vertical) serial ROI")))

        def on_undo_last(_e=None):
            if state["right_rect"] is not None:
                state["right_rect"] = None
                if state["right_outline"] is not None:
                    canvas.delete(state["right_outline"])
                    state["right_outline"] = None
                state["stage"] = "right"
                stage_var.set("RIGHT ROI removed. Draw RIGHT (vertical) serial ROI")
                return
            if state["top_rect"] is not None:
                state["top_rect"] = None
                if state["top_outline"] is not None:
                    canvas.delete(state["top_outline"])
                    state["top_outline"] = None
                state["stage"] = "top"
                stage_var.set("TOP ROI removed. Draw TOP (horizontal) serial ROI")

        top.bind("<BackSpace>", on_undo_last)

    def verify(self):
        if not self.preprocessed_path or not os.path.exists(self.preprocessed_path):
            messagebox.showwarning("Warning", "Please upload an image first.")
            return

        if self.detected_side not in ("FRONT", "BACK") or self.detected_denom not in ("RM50", "RM100"):
            messagebox.showwarning("Warning", "Denomination/Side not detected. Please upload again.")
            return

        side = self.detected_side
        denom = self.detected_denom

        try:
            if denom == "RM50" and side == "BACK":
                res = verify_dual_back(self.preprocessed_path, original_path=self.selected_path)
            elif denom == "RM50" and side == "FRONT":
                res = verify_dual(self.preprocessed_path, original_path=None)
            elif denom == "RM100" and side == "BACK":
                res = verify_dual_back_rm100(self.preprocessed_path, original_path=self.selected_path)
            else:
                res = verify_dual_rm100(self.preprocessed_path, original_path=None)

            final = res.get("final", "UNKNOWN")
            self.result_big.config(text=final)
            if final == "GENUINE":
                self.result_banner.config(text="RESULT: GENUINE", fg="#0a7d24")
            elif final == "COUNTERFEIT":
                self.result_banner.config(text="RESULT: COUNTERFEIT", fg="#c21f1f")
            else:
                self.result_banner.config(text=f"RESULT: {final}", fg="#9a6b00")

            info = []
            info.append(f"FINAL: {final}\n")
            info.append(f"DENOMINATION (auto): {denom}\n")
            info.append(f"SIDE (auto): {side}\n")
            info.append(f"FrontScore={self.front_score:.2f}  BackScore={self.back_score:.2f}\n\n")

            # If you want: show serial reason only when counterfeit AND back
            if side == "BACK" and final == "COUNTERFEIT" and res.get("serial_reason"):
                info.append("---- SERIAL REASON ----\n")
                info.append(res["serial_reason"] + "\n\n")

            info.append("---- REASONS ----\n")
            for r in (res.get("reasons") or []):
                info.append(f"- {r}\n")

            if side == "BACK":
                # Plain-language summary for non-technical users.
                serial_anomaly = bool(res.get("serial_anomaly", False))
                serial_bad_format = bool(res.get("serial_format_invalid", False))
                if final == "COUNTERFEIT":
                    if serial_anomaly and serial_bad_format:
                        info.append("\nWhy counterfeit: The top and right serial numbers are different, and at least one serial format is invalid.\n")
                    elif serial_anomaly:
                        info.append("\nWhy counterfeit: The top and right serial numbers are different.\n")
                    elif serial_bad_format:
                        info.append("\nWhy counterfeit: The serial format is invalid.\n")

                info.append("\n---- SERIAL OCR ----\n")
                info.append(f"Horizontal serial: {res.get('top_serial_display','')}\n")
                info.append(f"Vertical serial:   {res.get('right_serial_display','')}\n")
                info.append(f"Mismatch anomaly:  {res.get('serial_anomaly', False)}\n")
                info.append(f"Format invalid:    {res.get('serial_format_invalid', False)}\n")

            else:
                info.append("\nSerial OCR: N/A (Front)\n")

            self._render_feature_cards(self._build_feature_cards(res, side))
            self._write_details("".join(info))

        except Exception as e:
            messagebox.showerror("Verification error", str(e))
            self.result_big.config(text="-")
            self._render_feature_cards([])
            self.result_banner.config(text="RESULT: ERROR", fg="#c21f1f")
            self._write_details("ERROR:\n" + str(e))


if __name__ == "__main__":
    app = FakeNoteGUI()
    app.mainloop()
