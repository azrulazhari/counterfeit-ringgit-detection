"""Paths for shipped resources, private references, and local runtime data."""
import os
from pathlib import Path
import sys
from uuid import uuid4

APP_ROOT = Path(__file__).resolve().parent
GROUPS = {
    "RM50_FRONT": ("RM50_FRONT", "Rm50_FRONT"),
    "RM50_BACK": ("RM50_BACK",),
    "RM100_FRONT": ("RM100_FRONT", "RM 100_FRONT"),
    "RM100_BACK": ("RM100_BACK", "RM 100_Back", "RM100_Back"),
}


def dataset_root():
    return Path(os.environ.get("RINGGIT_DATASET_ROOT") or APP_ROOT / "dataset_split").expanduser().resolve()


def reference_folder(group, split, label):
    root = dataset_root()
    aliases = GROUPS[group]
    # Inspect directory names so alias precedence is identical on case-insensitive filesystems.
    existing = {entry.name: entry for entry in root.iterdir() if entry.is_dir()} if root.is_dir() else {}
    for alias in aliases:
        if alias in existing:
            return existing[alias] / split / label
    expected = root / aliases[0] / split / label
    raise RuntimeError(
        f"Missing reference folder for {group} {split}/{label}: {expected}. "
        f"Use a supported group name ({', '.join(aliases)}) under RINGGIT_DATASET_ROOT "
        "(see SETUP.md)."
    )


def processed_images(folder):
    folder = Path(folder)
    return sorted(str(entry) for entry in folder.iterdir()
                  if entry.is_file() and entry.name.lower().endswith("_p.png")) if folder.is_dir() else []


def require_references(group, split, label):
    folder = reference_folder(group, split, label)
    images = processed_images(folder)
    if not images:
        problem = "Missing reference folder" if not folder.is_dir() else "No processed reference images (*_p.png)"
        raise RuntimeError(
            f"{problem} for {group} {split}/{label}: {folder}. "
            "Set RINGGIT_DATASET_ROOT to the private dataset root and provision processed images "
            "(see SETUP.md)."
        )
    return images


def _default_runtime_home():
    home = Path.home()
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA") or home / "AppData" / "Local")
    if sys.platform == "darwin":
        return home / "Library" / "Application Support"
    return Path(os.environ.get("XDG_DATA_HOME") or home / ".local" / "share")


RUNTIME_ROOT = Path(os.environ.get("RINGGIT_RUNTIME_DIR") or
                    _default_runtime_home() / "ringgit-detector").expanduser().resolve()
SESSION_DIR = RUNTIME_ROOT / "sessions" / uuid4().hex


def config_path(filename):
    return APP_ROOT / "config" / filename


def roi_path():
    override = RUNTIME_ROOT / "serial_roi.json"
    return override if override.is_file() else config_path("serial_roi.json")


def save_roi(config):
    import json

    RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
    SESSION_DIR.mkdir(parents=True, exist_ok=True)
    temporary = SESSION_DIR / f"roi-{uuid4().hex}.json"
    try:
        temporary.write_text(json.dumps(config, indent=2), encoding="utf-8")
        temporary.replace(RUNTIME_ROOT / "serial_roi.json")
    finally:
        temporary.unlink(missing_ok=True)
