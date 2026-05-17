"""
EDA по сэмплу открыток LeX-10K (HF X-ART/LeX-10K).
Пишет графики и таблицы в outputs_stage_1/postcards_eda/.
"""
import ast
import json
import random
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))
from stage_1.paths import POSTCARDS_EDA_DIR


@dataclass
class Cfg:
    out_dir: Path = POSTCARDS_EDA_DIR
    figures_dir: Path = POSTCARDS_EDA_DIR / "figures"
    tables_dir: Path = POSTCARDS_EDA_DIR / "tables"

    lex_repo: str = "X-ART/LeX-10K"
    split: str = "train"

    max_rows: int = 2000
    grid_images: int = 48
    color_sample: int = 200

    seed: int = 42


def ensure_dirs(cfg):
    cfg.out_dir.mkdir(exist_ok=True)
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    cfg.tables_dir.mkdir(parents=True, exist_ok=True)


def save_hist(data, title, xlabel, out_path, bins=30):
    plt.figure()
    plt.hist(data, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_bar(counter, title, xlabel, out_path, topk=20):
    items = counter.most_common(topk)
    labels = [k for k, _ in items]
    values = [v for _, v in items]
    plt.figure(figsize=(10, 4))
    plt.bar(range(len(values)), values)
    plt.xticks(range(len(values)), labels, rotation=60, ha="right")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def tokenize_simple(text):
    text = (text or "").lower()
    text = re.sub(r"[^a-z0-9\s]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    return text.split()


def parse_ocr_result(x):
    if x is None:
        return []
    if isinstance(x, list):
        return x
    if isinstance(x, str):
        s = x.strip()
        if not s:
            return []
        try:
            return json.loads(s)
        except Exception:
            pass
        try:
            return ast.literal_eval(s)
        except Exception:
            return []
    return []


def extract_ocr_text_and_stats(ocr):
    o = parse_ocr_result(ocr)
    texts = []
    confs = []
    for block in o:
        try:
            if isinstance(block, list) and len(block) >= 2:
                payload = block[-1]
                if isinstance(payload, list) and len(payload) >= 1:
                    t = str(payload[0]).strip()
                    if t:
                        texts.append(t)
                    if len(payload) >= 2:
                        c = payload[1]
                        if isinstance(c, (int, float)):
                            confs.append(float(c))
        except Exception:
            continue
    return " ".join(texts).strip(), len(texts), confs


def pil_to_rgb(img):
    if img is None:
        return None
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, dict):
        if "path" in img:
            try:
                return Image.open(img["path"]).convert("RGB")
            except Exception:
                return None
        if "bytes" in img and img["bytes"] is not None:
            try:
                import io
                return Image.open(io.BytesIO(img["bytes"])).convert("RGB")
            except Exception:
                return None
    return None


def top_colors_hex(img_rgb, k=3):
    im = img_rgb.copy()
    im.thumbnail((256, 256))
    pal = im.convert("P", palette=Image.Palette.ADAPTIVE, colors=16)
    colors = pal.getcolors(maxcolors=256*256) or []
    colors.sort(reverse=True, key=lambda x: x[0])
    palette = pal.getpalette()
    out = []
    for _, idx in colors[:k]:
        r = palette[3*idx + 0]
        g = palette[3*idx + 1]
        b = palette[3*idx + 2]
        out.append(f"#{r:02x}{g:02x}{b:02x}")
    return out


GREET_PHRASES = [
    "happy birthday",
    "good morning",
    "good night",
    "congratulations",
    "thank you",
    "merry christmas",
    "happy new year",
    "happy anniversary",
    "get well soon",
    "i love you",
    "welcome",
    "sorry",
]

GREET_RE = re.compile(r"|".join([re.escape(p) for p in GREET_PHRASES]), re.I)


def eda_lex10k(cfg):
    ensure_dirs(cfg)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)

    from datasets import load_dataset

    ds = load_dataset(cfg.lex_repo, split=cfg.split, streaming=True)

    caption_lens = []
    post_aligned_lens = []
    ocr_text_lens = []
    ocr_boxes = []
    ocr_conf_all = []
    greet_counts = Counter()
    ocr_token_counts = Counter()
    caption_token_counts = Counter()

    sample_rows = []
    greet_examples = []

    color_counter = Counter()
    colors_done = 0

    n_processed = 0
    n_with_ocr = 0
    n_greeting = 0

    it = iter(ds)
    for _ in tqdm(range(cfg.max_rows), desc="Scanning LeX-10K (streaming)"):
        try:
            row = next(it)
        except StopIteration:
            break

        n_processed += 1

        caption = (row.get("caption") or "").strip()
        post_aligned = (row.get("post_aligned_caption") or "").strip()
        ocr_raw = row.get("ocr_result")

        caption_lens.append(len(caption))
        post_aligned_lens.append(len(post_aligned))

        caption_token_counts.update(tokenize_simple(caption))

        ocr_text, n_box, confs = extract_ocr_text_and_stats(ocr_raw)
        if n_box > 0:
            n_with_ocr += 1
            ocr_boxes.append(n_box)
            ocr_text_lens.append(len(ocr_text))
            ocr_conf_all.extend(confs)
            ocr_token_counts.update(tokenize_simple(ocr_text))

        text_for_greet = (caption + " " + ocr_text).lower()
        m = GREET_RE.findall(text_for_greet)
        if m:
            n_greeting += 1
            for mm in m:
                greet_counts[mm.lower()] += 1

            if len(greet_examples) < 80:
                greet_examples.append({
                    "image_name": row.get("image_name", ""),
                    "caption": caption,
                    "post_aligned_caption": post_aligned,
                    "ocr_text": ocr_text[:300],
                })

        if len(sample_rows) < cfg.grid_images:
            sample_rows.append(row)
        else:
            j = random.randint(0, n_processed - 1)
            if j < cfg.grid_images:
                sample_rows[j] = row

        if colors_done < cfg.color_sample:
            img = pil_to_rgb(row.get("image"))
            if img is not None:
                cols = top_colors_hex(img, k=3)
                for c in cols:
                    color_counter[c] += 1
                colors_done += 1

    stats = {
        "dataset": cfg.lex_repo,
        "split": cfg.split,
        "streaming": True,
        "max_rows_scanned": cfg.max_rows,
        "n_processed": n_processed,
        "pct_with_ocr": float(n_with_ocr / max(1, n_processed)),
        "pct_greeting_like": float(n_greeting / max(1, n_processed)),
        "caption_len_mean": float(np.mean(caption_lens) if caption_lens else 0.0),
        "caption_len_median": float(np.median(caption_lens) if caption_lens else 0.0),
        "post_aligned_len_mean": float(np.mean(post_aligned_lens) if post_aligned_lens else 0.0),
        "ocr_boxes_mean_on_ocr": float(np.mean(ocr_boxes) if ocr_boxes else 0.0),
        "ocr_text_len_mean_on_ocr": float(np.mean(ocr_text_lens) if ocr_text_lens else 0.0),
        "ocr_conf_mean": float(np.mean(ocr_conf_all) if ocr_conf_all else 0.0),
    }
    (cfg.tables_dir / "lex10k_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    if caption_lens:
        save_hist(caption_lens, "LeX-10K: caption length (chars)", "len(chars)",
                  cfg.figures_dir / "lex10k_caption_len_hist.png", bins=40)

    if post_aligned_lens:
        save_hist(post_aligned_lens, "LeX-10K: post_aligned_caption length (chars)", "len(chars)",
                  cfg.figures_dir / "lex10k_post_aligned_len_hist.png", bins=40)

    if ocr_boxes:
        save_hist(ocr_boxes, "LeX-10K: #OCR boxes per image (on rows with OCR)", "#boxes",
                  cfg.figures_dir / "lex10k_ocr_boxes_hist.png", bins=40)

    if ocr_text_lens:
        save_hist(ocr_text_lens, "LeX-10K: OCR text length (chars) (on rows with OCR)", "len(chars)",
                  cfg.figures_dir / "lex10k_ocr_text_len_hist.png", bins=40)

    if greet_counts:
        save_bar(greet_counts, "LeX-10K: greeting phrase counts (caption+OCR)", "phrase",
                 cfg.figures_dir / "lex10k_greeting_phrases.png", topk=20)

    if ocr_token_counts:
        save_bar(ocr_token_counts, "LeX-10K: top OCR tokens (simple tokenization)", "token",
                 cfg.figures_dir / "lex10k_top_ocr_tokens.png", topk=25)

    if color_counter:
        save_bar(color_counter, "LeX-10K: most frequent palette colors (top3 over sample)", "hex",
                 cfg.figures_dir / "lex10k_top_colors.png", topk=20)

    if greet_examples:
        import pandas as pd
        pd.DataFrame(greet_examples).to_csv(cfg.tables_dir / "lex10k_greeting_examples.csv", index=False)

    grid_imgs = []
    grid_titles = []
    for row in sample_rows:
        img = pil_to_rgb(row.get("image"))
        if img is None:
            continue
        caption = (row.get("caption") or "").strip()
        ocr_text, n_box, _ = extract_ocr_text_and_stats(row.get("ocr_result"))
        title = (ocr_text if ocr_text else caption)[:18]
        grid_imgs.append(img)
        grid_titles.append(title)

    if grid_imgs:
        cols = 8
        n = len(grid_imgs)
        rows = int(np.ceil(n / cols))
        plt.figure(figsize=(cols * 2.0, rows * 2.0))
        for i, (im, t) in enumerate(zip(grid_imgs, grid_titles)):
            ax = plt.subplot(rows, cols, i + 1)
            ax.imshow(im)
            ax.axis("off")
            ax.set_title(t, fontsize=8)
        plt.tight_layout()
        plt.savefig(cfg.figures_dir / "lex10k_sample_grid.png", dpi=200)
        plt.close()

    return stats


def main():
    run_eda = True
    max_rows = 2000
    color_sample = 200
    grid_images = 48

    cfg = Cfg()
    cfg.max_rows = max_rows
    cfg.color_sample = color_sample
    cfg.grid_images = grid_images

    ensure_dirs(cfg)

    if run_eda:
        stats = eda_lex10k(cfg)
        print("LeX-10K EDA stats:", stats)

    print(f"Done. Check {cfg.out_dir}/figures and {cfg.out_dir}/tables.")


if __name__ == "__main__":
    main()
