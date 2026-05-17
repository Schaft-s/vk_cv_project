"""
Сборка индекса: Qdrant (text_embed + img_embed) и BM25 по caption/OCR.

Вход: collected_dataset/records/*.json с готовыми embed_txt.
Выход: stage_2/qdrant_local/, stage_2/indices/bm25.pkl

  python stage_2/build_index.py --recreate
"""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
)
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from stage_2 import config as cfg
from stage_2.qdrant_utils import create_qdrant_client, describe_qdrant_backend


def iter_record_files(dataset_root):
    root = Path(dataset_root)
    files = []
    for sub in ("stickers", "postcards"):
        d = root / "records" / sub
        if d.exists():
            files.extend(sorted(d.glob("*.json")))
    return files


def load_record(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def safe_str(x):
    return str(x).strip() if x else ""


def detect_vector_dim(record_files):
    for rp in record_files:
        rec = load_record(rp)
        emb = rec.get("embed_txt")
        if emb and isinstance(emb, list) and len(emb) > 0:
            return len(emb)
    raise RuntimeError("Could not detect vector dimension from any record.")


def build_qdrant_index(record_files, client, dim: int, recreate: bool):
    if recreate and client.collection_exists(cfg.COLLECTION_NAME):
        print(f"Deleting existing collection: {cfg.COLLECTION_NAME}")
        client.delete_collection(cfg.COLLECTION_NAME)

    if not client.collection_exists(cfg.COLLECTION_NAME):
        print(f"Creating collection: {cfg.COLLECTION_NAME}  (dim={dim})")
        client.create_collection(
            collection_name=cfg.COLLECTION_NAME,
            vectors_config={
                "text_embed": VectorParams(size=dim, distance=Distance.COSINE),
                "img_embed": VectorParams(size=dim, distance=Distance.COSINE),
            },
        )
    else:
        print(f"Collection already exists: {cfg.COLLECTION_NAME}. Use --recreate to rebuild.")

    zero_vec = [0.0] * dim

    batch: list[PointStruct] = []
    skipped = 0
    total = len(record_files)

    for idx, rp in enumerate(tqdm(record_files, desc="Indexing records")):
        rec = load_record(rp)

        embed_txt = rec.get("embed_txt")
        if not embed_txt or not isinstance(embed_txt, list):
            skipped += 1
            continue

        embed_img = rec.get("embed_img")
        has_img_embed = bool(embed_img and isinstance(embed_img, list) and any(v != 0 for v in embed_img))

        img_vec = embed_img if has_img_embed else zero_vec

        # Payload stored alongside the vector for retrieval
        labeled_queries = []
        df = rec.get("dataset_fields") or {}
        if rec.get("item_type") == "sticker":
            lq = df.get("labeled_queries") or []
            if isinstance(lq, list):
                labeled_queries = lq

        payload = {
            "item_id":       rec.get("item_id", ""),
            "item_type":     rec.get("item_type", ""),
            "caption_1sent": safe_str(rec.get("caption_1sent")),
            "ocr_text":      safe_str(rec.get("ocr_text")),
            "emotion_class": safe_str(rec.get("emotion_class")),
            "has_text":      bool(rec.get("has_text")),
            "has_img_embed": has_img_embed,
            "image_file":    safe_str(rec.get("image_file")),
            "labeled_queries": labeled_queries,
        }

        # Use sequential integer IDs; store item_id in payload
        point = PointStruct(
            id=idx,
            vector={
                "text_embed": embed_txt,
                "img_embed":  img_vec,
            },
            payload=payload,
        )
        batch.append(point)

        if len(batch) >= 256:
            client.upsert(collection_name=cfg.COLLECTION_NAME, points=batch)
            batch.clear()

    if batch:
        client.upsert(collection_name=cfg.COLLECTION_NAME, points=batch)

    indexed = total - skipped
    print(f"Indexed {indexed}/{total} records (skipped {skipped} without embed_txt).")


def build_bm25_index(record_files, index_dir: str):
    Path(index_dir).mkdir(parents=True, exist_ok=True)

    corpus_tokens = []
    meta = []

    for rp in tqdm(record_files, desc="Building BM25"):
        rec = load_record(rp)
        if not rec.get("embed_txt"):  # skip records not in vector index
            continue

        cap = safe_str(rec.get("caption_1sent"))
        ocr = safe_str(rec.get("ocr_text"))
        text = (cap + " " + ocr).strip().lower()
        tokens = text.split()

        corpus_tokens.append(tokens)
        meta.append({
            "idx":      len(meta),
            "item_id":  rec.get("item_id", ""),
            "image_file": safe_str(rec.get("image_file")),
        })

    bm25 = BM25Okapi(corpus_tokens)

    bm25_path = os.path.join(index_dir, "bm25.pkl")
    meta_path = os.path.join(index_dir, "bm25_meta.json")

    with open(bm25_path, "wb") as f:
        pickle.dump(bm25, f)

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)

    print(f"BM25 index: {len(meta)} documents → {bm25_path}")


def main():
    parser = argparse.ArgumentParser(description="Build Qdrant + BM25 indices.")
    parser.add_argument("--dataset-root", default=cfg.DATASET_ROOT)
    parser.add_argument("--qdrant-mode",     default=cfg.QDRANT_MODE,
                        choices=["local", "server"])
    parser.add_argument("--qdrant-storage",  default=cfg.QDRANT_STORAGE,
                        help="Local path or ':memory:' (local mode only).")
    parser.add_argument("--qdrant-url",      default=cfg.QDRANT_URL,
                        help="Used only when --qdrant-mode=server.")
    parser.add_argument("--recreate",     action="store_true",
                        help="Delete and recreate Qdrant collection if it already exists.")
    parser.add_argument("--skip-qdrant",  action="store_true")
    parser.add_argument("--skip-bm25",    action="store_true")
    args = parser.parse_args()

    record_files = iter_record_files(args.dataset_root)
    if not record_files:
        raise SystemExit(f"No record files found under {args.dataset_root}/records/")

    print(f"Found {len(record_files)} record files.")

    dim = detect_vector_dim(record_files)
    print(f"Vector dimension: {dim}")

    if not args.skip_qdrant:
        print(f"Qdrant backend: {describe_qdrant_backend(mode=args.qdrant_mode, storage=args.qdrant_storage, url=args.qdrant_url)}")
        client = create_qdrant_client(
            mode=args.qdrant_mode,
            storage=args.qdrant_storage,
            url=args.qdrant_url,
        )
        build_qdrant_index(record_files, client, dim, recreate=args.recreate)

    if not args.skip_bm25:
        build_bm25_index(record_files, cfg.INDEX_DIR)

    print("\nDone. Index is ready.")


if __name__ == "__main__":
    main()
