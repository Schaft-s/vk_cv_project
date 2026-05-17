"""
EDA по собранному датасету collected_dataset (records + эмбеддинги).
Пишет в outputs_stage_1/collected/.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from stage_1.paths import COLLECTED_EDA_DIR

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from tqdm import tqdm
except Exception:
    tqdm = None


def read_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def safe_str(x):
    if x is None:
        return ""
    return str(x).strip()


def ensure_dirs(out_dir):
    fig = out_dir / "figures"
    tab = out_dir / "tables"
    fig.mkdir(parents=True, exist_ok=True)
    tab.mkdir(parents=True, exist_ok=True)
    return fig, tab


def save_hist(values, title, xlabel, out_path, bins=40):
    if not values:
        return
    plt.figure()
    plt.hist(values, bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_bar(counter, title, xlabel, out_path, topk=30):
    if not counter:
        return
    items = counter.most_common(topk)
    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    plt.figure(figsize=(max(10, int(topk * 0.45)), 4))
    plt.bar(range(len(vals)), vals)
    plt.xticks(range(len(vals)), labels, rotation=60, ha="right")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel("count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def iter_record_files(dataset_root):
    paths = []
    for sub in ["stickers", "postcards"]:
        d = dataset_root / "records" / sub
        if d.exists():
            paths.extend(sorted(d.glob("*.json")))
    return paths


def flatten_checks(rec):
    out = {}
    checks = rec.get("checks") or {}
    if not isinstance(checks, dict):
        return out
    for k, v in checks.items():
        if v is None:
            out[k] = "missing"
            continue
        if isinstance(v, dict):
            r = safe_str(v.get("result")).lower()
            if r in ("yes", "no", "uncertain"):
                out[k] = r
            elif r == "":
                out[k] = "missing"
            else:
                out[k] = "invalid"
        else:
            out[k] = "invalid"
    return out


def main():
    dataset_root = Path("collected_dataset")
    out_dir = COLLECTED_EDA_DIR
    topk = 30

    print(f"[EDA] dataset_root = {dataset_root.resolve()}", flush=True)
    print(f"[EDA] out_dir      = {out_dir.resolve()}", flush=True)

    if not dataset_root.exists():
        raise SystemExit(f"[EDA] ERROR: dataset_root does not exist: {dataset_root}")

    record_files = iter_record_files(dataset_root)
    print(f"[EDA] Found record files: {len(record_files)}", flush=True)

    if not record_files:
        raise SystemExit("[EDA] ERROR: No records found under collected_dataset/records/{stickers,postcards}/*.json")

    fig_dir, tab_dir = ensure_dirs(out_dir)

    cnt_type = Counter()
    cnt_has_text = Counter()
    cnt_emotion = Counter()
    cnt_rotation = Counter()
    cnt_embed_img = Counter()
    cnt_embed_txt = Counter()
    cnt_llm_error = Counter()
    cnt_embed_errors = Counter()
    cnt_palette = Counter()
    checks_counters = defaultdict(Counter)

    caption_lens, ocr_lens = [], []
    rows = []

    it = record_files
    if tqdm is not None:
        it = tqdm(record_files, desc="Reading records", ncols=100)

    for rp in it:
        try:
            rec = read_json(rp)
        except Exception:
            continue

        item_type = safe_str(rec.get("item_type")) or ("sticker" if "stickers" in str(rp) else "postcard")
        cnt_type[item_type] += 1

        has_text = bool(rec.get("has_text"))
        cnt_has_text[f"ALL:{has_text}"] += 1
        cnt_has_text[f"{item_type}:{has_text}"] += 1

        emo = safe_str(rec.get("emotion_class")) or "missing"
        cnt_emotion[f"ALL:{emo}"] += 1
        cnt_emotion[f"{item_type}:{emo}"] += 1

        rot = rec.get("rotation_cw")
        rot_s = str(rot) if rot is not None else "missing"
        cnt_rotation[f"ALL:{rot_s}"] += 1
        cnt_rotation[f"{item_type}:{rot_s}"] += 1

        emb_img_present = rec.get("embed_img") is not None
        emb_txt_present = rec.get("embed_txt") is not None
        cnt_embed_img[f"ALL:{emb_img_present}"] += 1
        cnt_embed_txt[f"ALL:{emb_txt_present}"] += 1
        cnt_embed_img[f"{item_type}:{emb_img_present}"] += 1
        cnt_embed_txt[f"{item_type}:{emb_txt_present}"] += 1

        llm = rec.get("llm") or {}
        llm_err = bool(safe_str(llm.get("error")))
        cnt_llm_error[f"ALL:{llm_err}"] += 1
        cnt_llm_error[f"{item_type}:{llm_err}"] += 1

        emb_meta = rec.get("embedder") or {}
        emb_err = bool(safe_str(emb_meta.get("embed_img_error")) or safe_str(emb_meta.get("embed_txt_error")))
        cnt_embed_errors[f"ALL:{emb_err}"] += 1
        cnt_embed_errors[f"{item_type}:{emb_err}"] += 1

        cap = safe_str(rec.get("caption_1sent"))
        if cap:
            caption_lens.append(len(cap))
        ocr = safe_str(rec.get("ocr_text"))
        if ocr:
            ocr_lens.append(len(ocr))

        pal = rec.get("palette_top3")
        if isinstance(pal, list):
            for c in pal:
                c = safe_str(c).lower()
                if c:
                    cnt_palette[f"ALL:{c}"] += 1
                    cnt_palette[f"{item_type}:{c}"] += 1

        flat = flatten_checks(rec)
        for ck, rv in flat.items():
            checks_counters[ck][f"ALL:{rv}"] += 1
            checks_counters[ck][f"{item_type}:{rv}"] += 1

        rows.append({
            "record_path": str(rp),
            "item_type": item_type,
            "item_id": safe_str(rec.get("item_id")),
            "has_text": has_text,
            "emotion_class": emo,
            "rotation_cw": rot_s,
            "caption_len": len(cap) if cap else np.nan,
            "ocr_len": len(ocr) if ocr else np.nan,
            "embed_img_present": emb_img_present,
            "embed_txt_present": emb_txt_present,
            "llm_error_present": llm_err,
        })

    df = pd.DataFrame(rows)
    df.to_csv(tab_dir / "records_compact.csv", index=False)

    total = int(sum(cnt_type.values()))
    summary = {
        "n_total": total,
        "by_type": dict(cnt_type),
        "has_text_rate_all": float(cnt_has_text.get("ALL:True", 0) / max(1, total)),
        "embed_img_rate_all": float(cnt_embed_img.get("ALL:True", 0) / max(1, total)),
        "embed_txt_rate_all": float(cnt_embed_txt.get("ALL:True", 0) / max(1, total)),
        "llm_error_rate_all": float(cnt_llm_error.get("ALL:True", 0) / max(1, total)),
        "embed_error_rate_all": float(cnt_embed_errors.get("ALL:True", 0) / max(1, total)),
        "caption_len_mean": float(np.nanmean(df["caption_len"])) if len(df) else 0.0,
        "ocr_len_mean": float(np.nanmean(df["ocr_len"])) if len(df) else 0.0,
    }
    (tab_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    def save_counter_csv(c, name, topk_save=500):
        pd.DataFrame(c.most_common(topk_save), columns=["key", "count"]).to_csv(tab_dir / name, index=False)

    save_counter_csv(cnt_emotion, "emotion_counts.csv", 2000)
    save_counter_csv(cnt_has_text, "has_text_counts.csv", 50)
    save_counter_csv(cnt_rotation, "rotation_counts.csv", 50)
    save_counter_csv(cnt_embed_img, "embed_img_present_counts.csv", 20)
    save_counter_csv(cnt_embed_txt, "embed_txt_present_counts.csv", 20)
    save_counter_csv(cnt_llm_error, "llm_error_counts.csv", 20)
    save_counter_csv(cnt_embed_errors, "embedder_error_counts.csv", 20)
    save_counter_csv(cnt_palette, "palette_color_counts.csv", 200)

    checks_dir = tab_dir / "checks"
    checks_dir.mkdir(parents=True, exist_ok=True)
    for ck, c in checks_counters.items():
        safe = ck.replace("/", "_")
        pd.DataFrame(c.most_common(50), columns=["key", "count"]).to_csv(checks_dir / f"{safe}_counts.csv", index=False)

    save_hist(caption_lens, "caption_1sent length (chars)", "len(chars)", fig_dir / "caption_len_hist.png")
    save_hist(ocr_lens, "ocr_text length (chars)", "len(chars)", fig_dir / "ocr_len_hist.png")

    emo_all = Counter({k.replace("ALL:", ""): v for k, v in cnt_emotion.items() if k.startswith("ALL:")})
    save_bar(emo_all, "Top emotions (ALL)", "emotion", fig_dir / "top_emotions_all.png", topk=topk)

    rot_all = Counter({k.replace("ALL:", ""): v for k, v in cnt_rotation.items() if k.startswith("ALL:")})
    save_bar(rot_all, "rotation_cw distribution (ALL)", "rotation", fig_dir / "rotation_all.png", topk=10)

    for ck in ["ocr_matches_dataset", "dataset_caption_match_image", "dataset_post_aligned_caption_match_image", "dataset_queries_match_image"]:
        if ck in checks_counters:
            c = checks_counters[ck]
            c_all = Counter({k.replace("ALL:", ""): v for k, v in c.items() if k.startswith("ALL:")})
            save_bar(c_all, f"Check results (ALL): {ck}", "result", fig_dir / f"check_{ck}_all.png", topk=10)

    print("\n[EDA] DONE.", flush=True)
    print("[EDA] Summary:", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    print(f"[EDA] Tables:  {tab_dir.resolve()}", flush=True)
    print(f"[EDA] Figures: {fig_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
