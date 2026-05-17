"""
Загрузка картинок для сеток: gif/webp/webm, пути относительно DATASET_ROOT.
"""

import subprocess
import tempfile
from pathlib import Path
from shutil import which

from PIL import Image, ImageSequence

_STAGE2_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _STAGE2_DIR.parent


def resolve_image_path(image_file, dataset_root):
    """Return an existing file path, trying repo root and dataset_root variants."""
    if not image_file or not str(image_file).strip():
        return None

    raw = Path(str(image_file).replace("\\", "/"))
    dr = Path(dataset_root)
    dr_name = dr.name
    candidates = []

    def add(p):
        if p not in candidates:
            candidates.append(p)

    if raw.is_absolute():
        add(raw)
    else:
        add(_REPO_ROOT / raw)
        add(Path.cwd() / raw)
        add(dr / raw)
        parts = raw.parts
        if parts and parts[0] == dr_name:
            add(dr / Path(*parts[1:]))
        if parts and parts[0] == "raw_images":
            add(dr / raw)
            add(_REPO_ROOT / dr / raw)

    for c in candidates:
        try:
            if c.is_file():
                return c.resolve()
        except OSError:
            continue
    return None


def _extract_webm_frame(webm_path):
    if which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not in PATH")
    with tempfile.TemporaryDirectory() as td:
        out_png = Path(td) / "frame0.png"
        cmd = [
            "ffmpeg", "-y",
            "-i", str(webm_path),
            "-frames:v", "1",
            str(out_png),
        ]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if p.returncode != 0 or not out_png.exists():
            err = p.stderr.decode("utf-8", errors="ignore")[:300]
            raise RuntimeError(f"ffmpeg failed: {err}")
        return Image.open(out_png).convert("RGBA")


def _first_visible_frame(im):
    """First frame with non-empty bounding box (some GIFs have blank frame 0)."""
    try:
        n = getattr(im, "n_frames", 1)
    except Exception:
        n = 1
    if n <= 1:
        return im.copy()

    best: Image.Image | None = None
    for frame in ImageSequence.Iterator(im):
        rgba = frame.convert("RGBA")
        if rgba.getbbox() is not None:
            return rgba
        if best is None:
            best = rgba
    return best if best is not None else im.convert("RGBA")


def load_image_frame(path):
    suffix = path.suffix.lower()
    if suffix == ".webm":
        return _extract_webm_frame(path)

    with Image.open(path) as im:
        if suffix in {".gif", ".webp"} or getattr(im, "n_frames", 1) > 1:
            return _first_visible_frame(im)
        frame = im.copy()
    if frame.mode == "P":
        return frame.convert("RGBA")
    if frame.mode != "RGBA":
        return frame.convert("RGBA")
    return frame


def load_image(image_file, dataset_root):
    p = resolve_image_path(image_file, dataset_root)
    if p is None:
        return None
    try:
        return load_image_frame(p)
    except Exception:
        return None


def load_image_reason(image_file, dataset_root):
    """Like load_image but returns a short reason when loading fails."""
    if not image_file or not str(image_file).strip():
        return None, "no path"
    p = resolve_image_path(image_file, dataset_root)
    if p is None:
        return None, "file missing"
    suffix = p.suffix.lower()
    if suffix == ".webm" and which("ffmpeg") is None:
        return None, "webm needs ffmpeg"
    try:
        return load_image_frame(p), ""
    except RuntimeError as e:
        if "ffmpeg" in str(e).lower():
            return None, "webm/ffmpeg error"
        return None, "load error"
    except Exception:
        return None, "load error"
