"""
Сбор collected_dataset: стикеры (StickerQueries) + открытки (LeX-10K).

VLM заполняет caption, OCR, emotion, checks; картинки копируются в raw_images/.
Эмбеддинги — отдельно: add_embeddings_qwen3_vl.py
"""
import argparse
import asyncio
import base64
import hashlib
import io
import json
import os
import random
import re
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from openai import AsyncOpenAI
from PIL import Image, ImageSequence
from pydantic import BaseModel, Field
from tqdm import tqdm


class YesNoUncertain(str, Enum):
    yes = "yes"
    no = "no"
    uncertain = "uncertain"


class EmotionClass(str, Enum):
    joy = "joy"
    sadness = "sadness"
    anger = "anger"
    fear = "fear"
    surprise = "surprise"
    disgust = "disgust"

    love_affection = "love_affection"
    gratitude = "gratitude"
    apology = "apology"
    congratulations = "congratulations"
    greeting = "greeting"
    farewell = "farewell"

    approval = "approval"
    disapproval = "disapproval"
    encouragement = "encouragement"
    comfort_support = "comfort_support"

    confusion = "confusion"
    curiosity = "curiosity"
    boredom = "boredom"
    tired = "tired"
    calm = "calm"
    excited = "excited"
    nervous = "nervous"
    embarrassed = "embarrassed"
    proud = "proud"
    disappointed = "disappointed"
    frustrated = "frustrated"
    anxious = "anxious"

    laughing = "laughing"
    sarcasm_irony = "sarcasm_irony"
    cringe = "cringe"
    facepalm = "facepalm"
    shrug = "shrug"
    wow = "wow"
    shocked = "shocked"

    thinking = "thinking"
    celebrating = "celebrating"
    crying = "crying"
    screaming = "screaming"

    neutral = "neutral"


class Check(BaseModel):
    notes: str = Field(..., description="Short explanation in English.")
    result: YesNoUncertain = Field(default=YesNoUncertain.uncertain)


class VLMOutput(BaseModel):
    caption_1sent: str = Field(..., description="Exactly one English sentence, <=20 words.")
    ocr_text: str = Field(..., description="Text visible in the image. Empty string if none.")
    has_text: bool = Field(..., description="True if any readable text is present.")
    emotion_class: EmotionClass = Field(..., description="One of the predefined emotion classes.")
    rotation_cw: Literal[0, 90, 180, 270] = Field(..., description="Clockwise rotation to make image upright/readable.")

    # Quality/consistency checks requested
    check_ocr_matches_dataset: Check = Field(..., description="Compare VLM OCR vs dataset OCR (if provided).")
    check_dataset_queries_match_image: Check = Field(..., description="StickerQueries: do labeled_queries match the image?")
    check_dataset_caption_match_image: Check = Field(..., description="LeX-10K: does caption match the image?")
    check_dataset_post_aligned_caption_match_image: Check = Field(..., description="LeX-10K: does post_aligned_caption match the image?")

    notes: str = Field(..., description="Any extra notes in English (short).")


VLM_JSON_SCHEMA = VLMOutput.model_json_schema()


@dataclass
class Cfg:
    out_root: Path

    raw_images_stickers: Path
    raw_images_postcards: Path
    llm_json_stickers: Path
    llm_json_postcards: Path
    records_stickers: Path
    records_postcards: Path
    manifests: Path

    hf_cache_dir: Path

    sticker_repo: str = "metchee/sticker-queries"
    sticker_csv_en: str = "sticker_queries_en_release.csv"
    lex_repo: str = "X-ART/LeX-10K"
    lex_split: str = "train"


def ensure_dirs(cfg):
    for p in [
        cfg.out_root,
        cfg.raw_images_stickers,
        cfg.raw_images_postcards,
        cfg.llm_json_stickers,
        cfg.llm_json_postcards,
        cfg.records_stickers,
        cfg.records_postcards,
        cfg.manifests,
        cfg.hf_cache_dir,
    ]:
        p.mkdir(parents=True, exist_ok=True)


def safe_stem(s, max_len=120):
    s = str(s).strip()
    s = s.replace("\\", "/")
    s = re.sub(r"\.[a-zA-Z0-9]{1,5}$", "", s)
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    if len(s) > max_len:
        h = hashlib.sha1(s.encode("utf-8")).hexdigest()[:12]
        s = s[: max_len - 13] + "_" + h
    if not s:
        s = hashlib.sha1(str(time.time()).encode("utf-8")).hexdigest()[:12]
    return s


def atomic_write_text(path, text, encoding="utf-8"):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding=encoding)
    tmp.replace(path)


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2))


def load_first_frame_any(path):
    suffix = path.suffix.lower()
    if suffix in [".png", ".jpg", ".jpeg", ".bmp", ".webp"]:
        return Image.open(path).convert("RGB")
    if suffix == ".gif":
        img = Image.open(path)
        try:
            if getattr(img, "is_animated", False):
                img = next(ImageSequence.Iterator(img))
        except Exception:
            pass
        return img.convert("RGB")
    if suffix == ".webm":
        return extract_first_frame_webm_ffmpeg(path).convert("RGB")
    return Image.open(path).convert("RGB")


def extract_first_frame_webm_ffmpeg(webm_path):
    from shutil import which
    if which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found in PATH; cannot extract frame from .webm")

    with tempfile.TemporaryDirectory() as td:
        out_png = Path(td) / "frame0.png"
        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(webm_path),
            "-frames:v", "1",
            str(out_png),
        ]
        import subprocess
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if p.returncode != 0 or not out_png.exists():
            raise RuntimeError(f"ffmpeg failed for {webm_path.name}: {p.stderr.decode('utf-8', errors='ignore')[:400]}")
        return Image.open(out_png).convert("RGB")


def top_colors_hex(img_rgb, k=3):
    im = img_rgb.copy()
    im.thumbnail((256, 256))
    pal = im.convert("P", palette=Image.Palette.ADAPTIVE, colors=16)
    colors = pal.getcolors(maxcolors=256 * 256) or []
    colors.sort(reverse=True, key=lambda x: x[0])
    palette = pal.getpalette() or []
    out = []
    for _, idx in colors[:k]:
        base = 3 * idx
        if base + 2 < len(palette):
            r, g, b = palette[base], palette[base + 1], palette[base + 2]
            out.append(f"#{r:02x}{g:02x}{b:02x}")
    return out


def encode_image_for_api(image_path, max_side=1024, prefer_png=False):
    img = load_first_frame_any(image_path)
    w, h = img.size
    scale = min(1.0, float(max_side) / float(max(w, h)))
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)))

    buf = io.BytesIO()
    if prefer_png:
        img.save(buf, format="PNG")
        mime = "image/png"
    else:
        img.save(buf, format="JPEG", quality=85, optimize=True)
        mime = "image/jpeg"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def download_stickers_csv(cfg):
    local_csv = cfg.out_root / "sources" / "stickers_queries_en_release.csv"
    local_csv.parent.mkdir(parents=True, exist_ok=True)
    if local_csv.exists():
        return local_csv

    p = Path(hf_hub_download(
        repo_id=cfg.sticker_repo,
        filename=cfg.sticker_csv_en,
        repo_type="dataset",
        cache_dir=str(cfg.hf_cache_dir),
    ))
    shutil.copyfile(p, local_csv)
    return local_csv


def hf_download_sticker_image(cfg, sticker_id):
    sid = str(sticker_id)
    filename = sid if ("/" in sid or "\\" in sid) else f"stickers/{sid}"
    p = Path(hf_hub_download(
        repo_id=cfg.sticker_repo,
        filename=filename,
        repo_type="dataset",
        cache_dir=str(cfg.hf_cache_dir),
    ))
    return p


def extract_lex_ocr_text(ocr_result):
    if ocr_result is None:
        return ""
    o = ocr_result
    if isinstance(o, str):
        s = o.strip()
        if not s:
            return ""
        try:
            o = json.loads(s)
        except Exception:
            try:
                import ast
                o = ast.literal_eval(s)
            except Exception:
                return ""
    if not isinstance(o, list):
        return ""

    texts = []
    for block in o:
        try:
            if isinstance(block, list) and len(block) >= 2:
                payload = block[-1]
                if isinstance(payload, list) and len(payload) >= 1:
                    t = str(payload[0]).strip()
                    if t:
                        texts.append(t)
        except Exception:
            continue
    return " ".join(texts).strip()


EMOTION_LIST = [e.value for e in EmotionClass]


def truncate(s, max_chars=700):
    s = (s or "").strip()
    if len(s) <= max_chars:
        return s
    return s[:max_chars].rstrip() + " ..."


def build_prompt_for_item(item):
    item_type = item["item_type"]
    dataset = item["source_dataset"]

    dataset_ocr_text = item.get("dataset_ocr_text", "")
    dataset_caption = item.get("dataset_caption", "")
    dataset_post_aligned = item.get("dataset_post_aligned_caption", "")
    dataset_queries = item.get("dataset_labeled_queries", [])

    prompt = f"""
You are curating a multimodal retrieval dataset (stickers + chat-like cards).
Return ONLY a JSON object that strictly follows the provided JSON Schema (no extra keys, no markdown).

General rules:
- All text fields must be in English.
- caption_1sent: EXACTLY one sentence, <= 20 words.
- ocr_text: ONLY text visible in the image (as plain text). If none, empty string "".
- rotation_cw: choose one of [0, 90, 180, 270] (clockwise) so that the image becomes upright and readable.
- emotion_class: choose exactly one from this list:
{EMOTION_LIST}

You will also fill 4 checks:
1) check_ocr_matches_dataset: compare your ocr_text with dataset OCR text (if provided).
2) check_dataset_queries_match_image: for StickerQueries labeled queries (if provided).
3) check_dataset_caption_match_image: for LeX caption (if provided).
4) check_dataset_post_aligned_caption_match_image: for LeX post_aligned_caption (if provided).

For any check where the dataset field is NOT provided, set result="uncertain" and explain in notes.

Context:
- item_type: {item_type}
- source_dataset: {dataset}

Dataset OCR text (may be empty):
{truncate(dataset_ocr_text, 400)}

Dataset caption (may be empty):
{truncate(dataset_caption, 700)}

Dataset post_aligned_caption (may be empty):
{truncate(dataset_post_aligned, 700)}

StickerQueries labeled_queries (may be empty):
{json.dumps(dataset_queries[:50], ensure_ascii=False)}

Now analyze the image and fill the schema fields.
""".strip()

    return prompt


async def call_vlm(
    client,
    model_name,
    prompt,
    image_path,
    json_schema,
    prefer_png,
    temperature=0.0,
):
    img_data_url = encode_image_for_api(image_path, max_side=1024, prefer_png=prefer_png)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": img_data_url}},
            ],
        }
    ]

    completion = await client.chat.completions.create(
        model=model_name,
        temperature=temperature,
        messages=messages,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "vlm_output",
                "schema": json_schema,
                "strict": True,
            },
        },
    )
    return completion.choices[0].message.content


def build_item_record(
    item,
    palette_top3,
    vlm_obj,
    vlm_error,
    model_name,
    raw_llm_path,
):
    rec = {
        "item_id": item["item_id"],
        "item_type": item["item_type"],
        "source_dataset": item["source_dataset"],
        "source_id": item["source_id"],
        "image_file": item["image_file"],

        "caption_1sent": None,
        "ocr_text": None,
        "palette_top3": palette_top3,
        "emotion_class": None,

        "rotation_cw": None,
        "has_text": None,
        "checks": None,

        "embed_img": None,
        "embed_txt": None,

        "llm": {
            "model_name": model_name,
            "raw_llm_json_path": raw_llm_path,
            "error": vlm_error,
        },

        "dataset_fields": item.get("dataset_fields", {}),
        "created_at_unix": int(time.time()),
    }

    if vlm_obj is not None:
        rec["caption_1sent"] = vlm_obj.get("caption_1sent")
        rec["ocr_text"] = vlm_obj.get("ocr_text")
        rec["emotion_class"] = vlm_obj.get("emotion_class")
        rec["rotation_cw"] = vlm_obj.get("rotation_cw")
        rec["has_text"] = vlm_obj.get("has_text")

        rec["checks"] = {
            "ocr_matches_dataset": vlm_obj.get("check_ocr_matches_dataset"),
            "dataset_queries_match_image": vlm_obj.get("check_dataset_queries_match_image"),
            "dataset_caption_match_image": vlm_obj.get("check_dataset_caption_match_image"),
            "dataset_post_aligned_caption_match_image": vlm_obj.get("check_dataset_post_aligned_caption_match_image"),
        }

    return rec


async def process_items_async(
    items,
    cfg,
    client,
    model_name,
    concurrency,
    resume,
):
    sem = asyncio.Semaphore(concurrency)

    async def process_one(item):
        item_type = item["item_type"]
        stem = item["stem"]
        image_path = Path(item["image_file"])

        if item_type == "sticker":
            raw_dir = cfg.llm_json_stickers
            rec_dir = cfg.records_stickers
            prefer_png = True
        else:
            raw_dir = cfg.llm_json_postcards
            rec_dir = cfg.records_postcards
            prefer_png = False

        raw_path = raw_dir / f"{stem}.json"
        rec_path = rec_dir / f"{stem}.json"

        if resume and rec_path.exists():
            return item["item_id"], "skip_record_exists"

        palette_top3 = item["palette_top3"]

        vlm_raw = None
        vlm_error = None

        if resume and raw_path.exists():
            vlm_raw = raw_path.read_text(encoding="utf-8")
        else:
            prompt = build_prompt_for_item(item)
            try:
                async with sem:
                    vlm_raw = await call_vlm(
                        client=client,
                        model_name=model_name,
                        prompt=prompt,
                        image_path=image_path,
                        json_schema=VLM_JSON_SCHEMA,
                        prefer_png=prefer_png,
                        temperature=0.0,
                    )
                atomic_write_text(raw_path, vlm_raw, encoding="utf-8")
            except Exception as e:
                vlm_error = f"{type(e).__name__}: {e}"
                atomic_write_json(raw_path, {"error": vlm_error})
                vlm_raw = None

        vlm_obj = None
        if vlm_raw is not None:
            try:
                vlm_obj = json.loads(vlm_raw)
            except Exception:
                try:
                    maybe = json.loads(raw_path.read_text(encoding="utf-8"))
                    if isinstance(maybe, dict) and "error" in maybe:
                        vlm_error = maybe["error"]
                except Exception:
                    vlm_error = (vlm_error or "") + " | parse_error_raw_json"

        record = build_item_record(
            item=item,
            palette_top3=palette_top3,
            vlm_obj=vlm_obj,
            vlm_error=vlm_error,
            model_name=model_name,
            raw_llm_path=str(raw_path.as_posix()),
        )
        atomic_write_json(rec_path, record)

        return item["item_id"], "ok" if vlm_error is None else "ok_with_error"

    tasks = [asyncio.create_task(process_one(it)) for it in items]

    for fut in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="VLM processing"):
        _item_id, _status = await fut


def build_cfg(out_root):
    cfg = Cfg(
        out_root=out_root,
        raw_images_stickers=out_root / "raw_images" / "stickers",
        raw_images_postcards=out_root / "raw_images" / "postcards",
        llm_json_stickers=out_root / "llm_json" / "stickers",
        llm_json_postcards=out_root / "llm_json" / "postcards",
        records_stickers=out_root / "records" / "stickers",
        records_postcards=out_root / "records" / "postcards",
        manifests=out_root / "manifests",
        hf_cache_dir=out_root / "hf_cache",
    )
    ensure_dirs(cfg)
    return cfg


def collect_sticker_items(cfg):
    csv_path = download_stickers_csv(cfg)
    df = pd.read_csv(csv_path)

    items = []

    for row in tqdm(df.itertuples(index=False), total=len(df), desc="Preparing sticker items"):
        sticker_id = getattr(row, "sticker_id")
        labeled_queries = getattr(row, "labeled_queries")

        src_path = hf_download_sticker_image(cfg, sticker_id=str(sticker_id))
        ext = src_path.suffix.lower()

        stem = safe_stem(str(sticker_id))
        dst_path = cfg.raw_images_stickers / f"{stem}{ext}"

        if not dst_path.exists():
            shutil.copyfile(src_path, dst_path)

        palette = []
        try:
            img_rgb = load_first_frame_any(dst_path)
            palette = top_colors_hex(img_rgb, k=3)
        except Exception:
            palette = []

        queries_list = []
        if isinstance(labeled_queries, str) and labeled_queries.strip():
            queries_list = [q.strip() for q in labeled_queries.split(",") if q.strip()]

        item = {
            "item_id": f"sticker:{stem}",
            "stem": stem,
            "item_type": "sticker",
            "source_dataset": "metchee/sticker-queries",
            "source_id": str(sticker_id),
            "image_file": str(dst_path.as_posix()),
            "palette_top3": palette,

            "dataset_ocr_text": "",
            "dataset_caption": "",
            "dataset_post_aligned_caption": "",
            "dataset_labeled_queries": queries_list,

            "dataset_fields": {
                "sticker_id": str(sticker_id),
                "labeled_queries": queries_list,
                "original_ext": ext,
            },
        }
        items.append(item)

    return items


def collect_postcard_items_lex(cfg, n, seed, shuffle_buffer=5000):
    from datasets import load_dataset

    ds = load_dataset(
        cfg.lex_repo,
        split=cfg.lex_split,
        streaming=True,
        cache_dir=str(cfg.hf_cache_dir),
    )

    ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)

    items = []

    it = iter(ds)
    taken = 0
    pbar = tqdm(total=n, desc="Preparing postcard items (LeX-10K sample)")

    while taken < n:
        try:
            row = next(it)
        except StopIteration:
            break
        except Exception as e:
            print(f"Warning: stopped early at {taken}/{n}: {e}")
            break

        image_name = str(row.get("image_name", f"lex_{taken}"))
        stem = safe_stem(image_name)

        img = row.get("image")
        if not isinstance(img, Image.Image):
            continue
        dst_path = cfg.raw_images_postcards / f"{stem}.png"
        if not dst_path.exists():
            img_rgb = img.convert("RGB")
            img_rgb.save(dst_path, format="PNG")

        caption = str(row.get("caption") or "")
        post_aligned = str(row.get("post_aligned_caption") or "")
        ocr_result = row.get("ocr_result")
        dataset_ocr_text = extract_lex_ocr_text(ocr_result)

        palette = []
        try:
            img_rgb2 = Image.open(dst_path).convert("RGB")
            palette = top_colors_hex(img_rgb2, k=3)
        except Exception:
            palette = []

        item = {
            "item_id": f"postcard:{stem}",
            "stem": stem,
            "item_type": "postcard",
            "source_dataset": "X-ART/LeX-10K",
            "source_id": image_name,
            "image_file": str(dst_path.as_posix()),
            "palette_top3": palette,

            "dataset_ocr_text": dataset_ocr_text,
            "dataset_caption": caption,
            "dataset_post_aligned_caption": post_aligned,
            "dataset_labeled_queries": [],

            "dataset_fields": {
                "image_name": image_name,
                "caption": caption,
                "post_aligned_caption": post_aligned,
                "dataset_ocr_text": dataset_ocr_text,
                "ocr_result_raw": ocr_result,
            },
        }
        items.append(item)
        taken += 1
        pbar.update(1)

    pbar.close()
    return items


def write_manifest_jsonl(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({
                "item_id": it["item_id"],
                "item_type": it["item_type"],
                "source_dataset": it["source_dataset"],
                "source_id": it["source_id"],
                "image_file": it["image_file"],
                "record_json": (
                    f"records/stickers/{it['stem']}.json"
                    if it["item_type"] == "sticker"
                    else f"records/postcards/{it['stem']}.json"
                ),
                "llm_json": (
                    f"llm_json/stickers/{it['stem']}.json"
                    if it["item_type"] == "sticker"
                    else f"llm_json/postcards/{it['stem']}.json"
                ),
            }, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_root", type=str, default="collected_dataset")

    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--base_url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--api_key", type=str, default="EMPTY")

    parser.add_argument("--postcards_n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shuffle_buffer", type=int, default=5000)

    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--resume", action="store_true")

    parser.add_argument("--stickers_only", action="store_true")
    parser.add_argument("--postcards_only", action="store_true")

    args = parser.parse_args()

    out_root = Path(args.out_root)
    cfg = build_cfg(out_root)

    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key)

    items_stickers = []
    items_postcards = []

    if not args.postcards_only:
        items_stickers = collect_sticker_items(cfg)
        write_manifest_jsonl(cfg.manifests / "stickers.jsonl", items_stickers)

    if not args.stickers_only:
        items_postcards = collect_postcard_items_lex(cfg, n=args.postcards_n, seed=args.seed, shuffle_buffer=args.shuffle_buffer)
        write_manifest_jsonl(cfg.manifests / "postcards.jsonl", items_postcards)

    items_all = items_stickers + items_postcards
    print(f"Total items to process with VLM: {len(items_all)}")

    if len(items_all) == 0:
        print("Nothing to do.")
        return

    asyncio.run(process_items_async(
        items=items_all,
        cfg=cfg,
        client=client,
        model_name=args.model_name,
        concurrency=args.concurrency,
        resume=args.resume,
    ))

    print("\nDONE.")
    print(f"Output root: {cfg.out_root.resolve()}")
    print("Directories created:")
    print(f"- {cfg.raw_images_stickers}")
    print(f"- {cfg.raw_images_postcards}")
    print(f"- {cfg.llm_json_stickers}")
    print(f"- {cfg.llm_json_postcards}")
    print(f"- {cfg.records_stickers}")
    print(f"- {cfg.records_postcards}")
    print(f"- {cfg.manifests}")
    print("\nIf you have .webm stickers and see 'ffmpeg not found' errors, install ffmpeg and re-run with --resume.")


if __name__ == "__main__":
    main()

# TODO: stickers GIF handling review
