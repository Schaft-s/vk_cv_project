"""
Генерация стикера через OpenRouter (или прокси) + удаление зелёного фона (chroma key).

  python stage_2/generate.py "crying cat"
  python stage_2/demo_generate.py
"""
import argparse
import base64
import io
import sys
import time
from pathlib import Path

import httpx
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))
from stage_2 import config as cfg


# ---------------------------------------------------------------------------
# Chroma key constants — targeting green hue
#   PIL's colorsys / HSV operates in [0,1] floats
#   For green: H ≈ 0.333 (120° / 360°)
# ---------------------------------------------------------------------------

def _chromakey_mask(img: Image.Image) -> Image.Image:
    """
    Return an 'L'-mode image where green pixels are 0 (transparent)
    and everything else is 255 (opaque).

    Works entirely in PIL without numpy/opencv.
    """
    import colorsys

    hue_center = cfg.CHROMAKEY_HUE / 360.0        # normalised [0, 1]
    hue_tol    = cfg.CHROMAKEY_TOL  / 360.0
    sat_min    = cfg.CHROMAKEY_SAT_MIN
    val_min    = cfg.CHROMAKEY_VAL_MIN

    rgb = img.convert("RGB")
    width, height = rgb.size
    pixels = rgb.load()

    mask = Image.new("L", (width, height), 255)
    mask_px = mask.load()

    for y in range(height):
        for x in range(width):
            r, g, b = pixels[x, y]
            h, s, v = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
            # Hue wraps around at 0/1; handle both sides
            hue_diff = min(abs(h - hue_center), 1.0 - abs(h - hue_center))
            if hue_diff < hue_tol and s >= sat_min and v >= val_min:
                mask_px[x, y] = 0

    return mask


def remove_chromakey(
    img: Image.Image,
    feather_radius: int = 1,
) -> Image.Image:
    """
    Remove the chroma-key (green) background from an image.
    Returns RGBA image with transparent background.
    """
    mask = _chromakey_mask(img)

    # Simple edge feathering using a box blur on the mask to soften hard edges
    if feather_radius > 0:
        from PIL.ImageFilter import GaussianBlur
        mask = mask.filter(GaussianBlur(radius=feather_radius))

    rgba = img.convert("RGBA")
    rgba.putalpha(mask)
    return rgba


def _build_gen_prompt(user_prompt: str) -> str:
    return (
        f"{user_prompt}, "
        "flat illustration style, sticker art, "
        "on a solid bright green background (#00FF00), "
        "no shadows, no gradient, no texture on background"
    )


def generate_image_raw(prompt: str, timeout: int = cfg.GEN_TIMEOUT) -> Image.Image:
    """
    Call the generation API and return a PIL Image (RGB).
    Expects an OpenAI-compatible /v1/images/generations endpoint.
    Response format: {"data": [{"b64_json": "..."}]}
    """
    payload = {
        "model":           cfg.GEN_MODEL,
        "prompt":          prompt,
        "n":               1,
        "size":            cfg.GEN_SIZE,
        "response_format": "b64_json",
    }
    headers = {}
    if cfg.OPENROUTER_API_KEY:
        headers["Authorization"] = f"Bearer {cfg.OPENROUTER_API_KEY}"
    if cfg.OPENROUTER_REFERER:
        headers["HTTP-Referer"] = cfg.OPENROUTER_REFERER
    if cfg.OPENROUTER_TITLE:
        headers["X-Title"] = cfg.OPENROUTER_TITLE

    r = httpx.post(cfg.GEN_URL, json=payload, headers=headers, timeout=timeout)
    r.raise_for_status()
    data = r.json()

    first = (data.get("data") or [{}])[0]
    b64 = first.get("b64_json")
    img_url = first.get("url")
    if not b64 and not img_url:
        raise ValueError(f"Unexpected generation API response: {data}")

    if b64:
        img_bytes = base64.b64decode(b64)
    else:
        resp = httpx.get(img_url, timeout=timeout)
        resp.raise_for_status()
        img_bytes = resp.content
    return Image.open(io.BytesIO(img_bytes)).convert("RGB")


def generate_sticker(
    user_prompt: str,
    timeout: int = cfg.GEN_TIMEOUT,
    feather_radius: int = 1,
) -> Image.Image:
    """
    High-level entry point:
    1. Build chroma-key prompt.
    2. Call generation API.
    3. Remove green background.
    4. Return RGBA PIL Image.
    """
    prompt = _build_gen_prompt(user_prompt)
    img = generate_image_raw(prompt, timeout=timeout)
    return remove_chromakey(img, feather_radius=feather_radius)


def save_sticker(img: Image.Image, save_dir: str, prefix: str = "sticker") -> Path:
    """Save RGBA image to save_dir/prefix_<timestamp>.png."""
    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = int(time.time())
    out_path = out_dir / f"{prefix}_{ts}.png"
    img.save(out_path, format="PNG")
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate a sticker from a text prompt.")
    parser.add_argument("prompt", help="What to generate, e.g. 'crying cat'")
    parser.add_argument("--save-dir", default=cfg.DEMO_DIR)
    parser.add_argument("--no-remove-bg", action="store_true",
                        help="Skip background removal (save raw generated image).")
    parser.add_argument("--show", action="store_true",
                        help="Try to show the image with PIL (requires display).")
    args = parser.parse_args()

    print(f"Generating: '{args.prompt}'")
    print(f"  Gen URL:  {cfg.GEN_URL}")
    print(f"  Gen model:{cfg.GEN_MODEL}")
    cfg.require_openrouter_api_key()

    t0 = time.time()
    if args.no_remove_bg:
        img = generate_image_raw(_build_gen_prompt(args.prompt))
    else:
        img = generate_sticker(args.prompt)

    elapsed = round(time.time() - t0, 1)
    print(f"  Generated in {elapsed}s")

    path = save_sticker(img, args.save_dir)
    print(f"  Saved: {path}")

    if args.show:
        try:
            img.show()
        except Exception as e:
            print(f"  Could not show image: {e}")


if __name__ == "__main__":
    main()
