"""
EDA по сэмплу стикеров из HF (metchee/sticker-queries).
Пишет графики и таблицы в outputs_stage_1/stickers_eda/.
"""
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from PIL import Image, ImageSequence
from tqdm import tqdm

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent.parent))
from stage_1.paths import STICKERS_EDA_DIR


@dataclass
class Cfg:
    out_dir: Path = STICKERS_EDA_DIR
    figures_dir: Path = STICKERS_EDA_DIR / "figures"
    tables_dir: Path = STICKERS_EDA_DIR / "tables"

    sticker_repo: str = "metchee/sticker-queries"
    sticker_csv_en: str = "sticker_queries_en_release.csv"

    stickers_sample_images: int = 48
    stickers_baseline_n: int = 300


def ensure_dirs(cfg):
    cfg.out_dir.mkdir(exist_ok=True)
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    cfg.tables_dir.mkdir(parents=True, exist_ok=True)


def safe_split_queries(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return []
    s = str(x).strip()
    if not s:
        return []
    parts = [p.strip() for p in s.split(",")]
    return [p for p in parts if p]


def load_first_frame(path):
    img = Image.open(path)
    try:
        if getattr(img, "is_animated", False):
            img = next(ImageSequence.Iterator(img))
    except Exception:
        pass
    return img.convert("RGBA")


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


def download_stickers(cfg):
    ensure_dirs(cfg)
    csv_path = Path(hf_hub_download(
        repo_id=cfg.sticker_repo,
        filename=cfg.sticker_csv_en,
        repo_type="dataset",
    ))

    cached = cfg.tables_dir / "stickers_queries_en_released.csv"
    if not cached.exists():
        cached.write_bytes(csv_path.read_bytes())
    return cached


def eda_stickers(cfg, stickers_csv):
    ensure_dirs(cfg)
    df = pd.read_csv(stickers_csv)

    expected = {"sticker_id", "labeled_queries"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"StickerQueries CSV missing columns: {missing}. Columns: {list(df.columns)}")

    df["queries_list"] = df["labeled_queries"].apply(safe_split_queries)
    df["n_queries"] = df["queries_list"].apply(len)

    stats = {
        "n_rows": int(len(df)),
        "n_unique_stickers": int(df["sticker_id"].nunique()),
        "avg_queries_per_sticker": float(df["n_queries"].mean()),
        "median_queries_per_sticker": float(df["n_queries"].median()),
        "pct_empty_queries": float((df["n_queries"] == 0).mean()),
    }
    (cfg.tables_dir / "stickers_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    save_hist(
        df["n_queries"].tolist(),
        title="StickerQueries: number of labeled queries per sticker",
        xlabel="#queries",
        out_path=cfg.figures_dir / "stickers_n_queries_hist.png",
        bins=30,
    )

    all_q = []
    for qs in df["queries_list"].tolist():
        all_q.extend([q.lower() for q in qs])
    cnt = Counter(all_q)
    save_bar(
        cnt,
        title="StickerQueries: most frequent query labels (lowercased)",
        xlabel="query",
        out_path=cfg.figures_dir / "stickers_top_queries.png",
        topk=25,
    )

    df_img = df[df["sticker_id"].str.lower().str.endswith((".png", ".jpg", ".jpeg", ".gif"))].copy()
    if len(df_img) == 0:
        print("No raster sticker images found for visualization (only webm?). Skipping grid.")
        return df

    sample_n = min(cfg.stickers_sample_images, len(df_img))
    df_sample = df_img.sample(n=sample_n, random_state=42).reset_index(drop=True)

    local_paths = []
    for sid in tqdm(df_sample["sticker_id"].tolist(), desc="Downloading sample sticker images"):
        fn = sid if ("/" in str(sid) or "\\" in str(sid)) else f"stickers/{sid}"
        p = Path(hf_hub_download(
            repo_id=cfg.sticker_repo,
            filename=fn,
            repo_type="dataset",
        ))
        local_paths.append(p)
    df_sample["local_path"] = [str(p) for p in local_paths]

    cols = 8
    rows = int(np.ceil(sample_n / cols))
    plt.figure(figsize=(cols * 2.0, rows * 2.0))
    for i, row in df_sample.iterrows():
        ax = plt.subplot(rows, cols, i + 1)
        img = load_first_frame(Path(row["local_path"]))
        ax.imshow(img)
        ax.axis("off")
        qs = row["queries_list"]
        title = qs[0] if qs else "∅"
        ax.set_title(title[:18], fontsize=8)
    plt.tight_layout()
    plt.savefig(cfg.figures_dir / "stickers_sample_grid.png", dpi=200)
    plt.close()

    df_sample[["sticker_id", "labeled_queries", "local_path"]].to_csv(
        cfg.tables_dir / "stickers_sample_preview.csv",
        index=False,
    )

    return df


def baseline_clip_stickers(cfg, df):
    try:
        import torch
        import open_clip
    except Exception as e:
        raise RuntimeError(
            "CLIP baseline requires torch + open_clip_torch.\n"
            f"Original error: {e}"
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"

    df2 = df.copy()
    df2["queries_list"] = df2["labeled_queries"].apply(safe_split_queries)
    df2["first_query"] = df2["queries_list"].apply(lambda x: x[0] if len(x) else None)

    df2 = df2[df2["first_query"].notna()]
    df2 = df2[df2["sticker_id"].str.lower().str.endswith((".png", ".jpg", ".jpeg", ".gif"))]
    if len(df2) < 10:
        raise ValueError("Not enough usable sticker rows for baseline (need >=10).")

    n = min(cfg.stickers_baseline_n, len(df2))
    df2 = df2.sample(n=n, random_state=42).reset_index(drop=True)

    local_paths = []
    for sid in tqdm(df2["sticker_id"].tolist(), desc="Downloading sticker images for baseline"):
        fn = sid if ("/" in str(sid) or "\\" in str(sid)) else f"stickers/{sid}"
        p = Path(hf_hub_download(
            repo_id=cfg.sticker_repo,
            filename=fn,
            repo_type="dataset",
        ))
        local_paths.append(p)
    df2["local_path"] = [str(p) for p in local_paths]

    model, preprocess, tokenizer = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    model = model.to(device).eval()

    img_embs = []
    bs = 32
    with torch.no_grad():
        for i in tqdm(range(0, n, bs), desc="Encoding images"):
            batch_paths = df2["local_path"].iloc[i:i+bs].tolist()
            imgs = []
            for p in batch_paths:
                im = load_first_frame(Path(p)).convert("RGB")
                imgs.append(preprocess(im))
            img_tensor = torch.stack(imgs).to(device)
            e = model.encode_image(img_tensor).float()
            e = e / e.norm(dim=-1, keepdim=True)
            img_embs.append(e.cpu())
    img_emb = torch.cat(img_embs, dim=0)

    texts = df2["first_query"].tolist()
    txt_embs = []
    with torch.no_grad():
        for i in tqdm(range(0, n, bs), desc="Encoding texts"):
            batch_text = texts[i:i+bs]
            t = tokenizer(batch_text).to(device)
            e = model.encode_text(t).float()
            e = e / e.norm(dim=-1, keepdim=True)
            txt_embs.append(e.cpu())
    txt_emb = torch.cat(txt_embs, dim=0)

    sims = txt_emb @ img_emb.T
    sorted_idx = torch.argsort(sims, dim=1, descending=True)

    ks = [1, 5, 10]
    ranks = []
    for i in range(n):
        order = sorted_idx[i].tolist()
        rank = order.index(i) + 1
        ranks.append(rank)
    ranks = np.array(ranks)

    recall = {f"R@{k}": float(np.mean(ranks <= k)) for k in ks}
    mrr = float(np.mean(1.0 / ranks))

    metrics = {
        "n_eval": int(n),
        "device": device,
        **recall,
        "MRR": mrr,
    }
    (cfg.tables_dir / "stickers_clip_baseline_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return metrics


def main():
    run_download = True
    run_eda = True
    run_baseline = False
    run_all = False

    if run_all:
        run_download = run_eda = run_baseline = True

    cfg = Cfg()
    ensure_dirs(cfg)

    stickers_csv = None

    if run_download:
        print("[1/3] Downloading sticker dataset files...")
        stickers_csv = download_stickers(cfg)

    if run_eda:
        print("[2/3] Running sticker EDA...")
        if stickers_csv is None:
            stickers_csv = cfg.tables_dir / "stickers_queries_en_released.csv"
        eda_stickers(cfg, stickers_csv)

    if run_baseline:
        print("[3/3] Running sticker baseline (optional)...")
        stickers_csv = cfg.tables_dir / "stickers_queries_en_released.csv"
        df_stickers = pd.read_csv(stickers_csv)
        try:
            metrics = baseline_clip_stickers(cfg, df_stickers)
            print("CLIP baseline metrics:", metrics)
        except Exception as e:
            print("Baseline skipped/failed:", e)

    print(f"Done. Check {cfg.out_dir}/figures and {cfg.out_dir}/tables.")


if __name__ == "__main__":
    main()
