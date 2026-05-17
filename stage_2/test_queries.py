"""
Сбор тестовых запросов для evaluate и ручной проверки.

  sticker — top-100 тегов из labeled_queries (все item_id с этим тегом = relevant)
  postcard — короткий перефраз OCR, не копия строки с открытки

Выход: stage_2/test_queries.json, stage_2/manual_queries.json
"""
import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from stage_2 import config as cfg

_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for",
    "is", "it", "my", "by", "with", "from", "as", "be", "are", "was",
})

_POSTCARD_FILLERS = (
    "album", "cover", "poster", "music", "book", "label", "card", "print", "art",
)


def iter_record_files(dataset_root: str, subdir: str):
    d = Path(dataset_root) / "records" / subdir
    if not d.exists():
        return []
    return sorted(d.glob("*.json"))


def load_record(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _ocr_tokens(ocr):
    return [t for t in re.findall(r"[\w']+", ocr.lower()) if t]


def _is_near_ocr_copy(query, ocr):
    """True if query is too close to raw OCR (exact, substring, or contiguous span)."""
    q_norm = " ".join(_ocr_tokens(query))
    o_norm = " ".join(_ocr_tokens(ocr))
    if not q_norm:
        return True
    if q_norm == o_norm:
        return True
    if q_norm in o_norm or o_norm in q_norm:
        return True
    q_tok = q_norm.split()
    o_tok = o_norm.split()
    if len(q_tok) <= len(o_tok):
        for i in range(len(o_tok) - len(q_tok) + 1):
            if o_tok[i : i + len(q_tok)] == q_tok:
                return True
    return False


def paraphrase_ocr_query(ocr, item_id):
    """
    Build a 2–3 word search query loosely related to OCR, not a copy-paste.
    Deterministic per item_id (reproducible builds).
    """
    rng = random.Random(hash(item_id) & 0xFFFFFFFF)
    raw = ocr.lower().strip()
    tokens = [t for t in _ocr_tokens(raw) if len(t) >= 2 and t not in _STOPWORDS]
    if len(tokens) < 2:
        tokens = [t for t in _ocr_tokens(raw) if len(t) >= 2]
    if not tokens:
        tokens = [t for t in _ocr_tokens(raw) if t]

    fillers = [f for f in _POSTCARD_FILLERS if f not in raw]
    best = None

    for _ in range(24):
        pick_n = min(3, max(2, len(tokens)))
        if len(tokens) >= pick_n:
            chosen = rng.sample(tokens, pick_n)
        else:
            chosen = list(tokens)
        if len(chosen) < 3 and fillers and rng.random() < 0.65:
            chosen.append(rng.choice(fillers))
        rng.shuffle(chosen)
        query = " ".join(chosen[:3])
        if 2 <= len(query.split()) <= 3 and not _is_near_ocr_copy(query, raw):
            return query
        if best is None:
            best = query

    # Last resort: generic filler + one OCR keyword, reversed order
    keyword = tokens[rng.randint(0, len(tokens) - 1)] if tokens else "text"
    filler = rng.choice(fillers) if fillers else "cover"
    query = f"{filler} {keyword}"
    if _is_near_ocr_copy(query, raw) and len(tokens) >= 2:
        query = f"{tokens[-1]} {tokens[0]}"
    return query


def build_sticker_queries(
    dataset_root: str,
    max_queries: int,
    max_query_len: int,
) -> list[dict]:
    files = iter_record_files(dataset_root, "stickers")
    query_to_ids: dict[str, set] = defaultdict(set)

    for rp in tqdm(files, desc="Scanning sticker records"):
        rec = load_record(rp)
        item_id = rec.get("item_id", "")
        if not item_id:
            continue

        df = rec.get("dataset_fields") or {}
        labeled_queries = df.get("labeled_queries") or []
        if not isinstance(labeled_queries, list):
            continue

        for q in labeled_queries:
            q = str(q).strip()
            if q and len(q) <= max_query_len:
                query_to_ids[q.lower()].add(item_id)

    ranked = sorted(query_to_ids.items(), key=lambda x: len(x[1]), reverse=True)
    selected = ranked[:max_queries]

    result = []
    for q, ids in selected:
        result.append({
            "query":        q,
            "relevant_ids": sorted(ids),
            "query_type":   "sticker_label",
            "n_relevant":   len(ids),
        })

    return result


def build_postcard_queries(
    dataset_root: str,
    max_queries: int,
    seed: int,
) -> list[dict]:
    files = iter_record_files(dataset_root, "postcards")

    candidates = []
    for rp in tqdm(files, desc="Scanning postcard records"):
        rec = load_record(rp)
        item_id = rec.get("item_id", "")
        if not item_id:
            continue
        if not rec.get("has_text"):
            continue
        ocr = str(rec.get("ocr_text") or "").strip()
        if 4 <= len(ocr) <= 50 and "\n" not in ocr:
            query = paraphrase_ocr_query(ocr, item_id)
            candidates.append({
                "query":        query,
                "ocr_text":     ocr,
                "relevant_ids": [item_id],
                "query_type":   "postcard_ocr",
                "n_relevant":   1,
            })

    random.seed(seed)
    random.shuffle(candidates)

    seen = set()
    result = []
    for c in candidates:
        if c["query"] in seen:
            continue
        seen.add(c["query"])
        result.append(c)
        if len(result) >= max_queries:
            break

    return result


def build_manual_subset(
    sticker_qs: list[dict],
    postcard_qs: list[dict],
    n_sticker: int,
    n_postcard: int,
    seed: int,
) -> list[dict]:
    """30 sticker + 10 postcard queries for interactive manual validation."""
    rng = random.Random(seed)
    stickers = list(sticker_qs)
    postcards = list(postcard_qs)
    rng.shuffle(stickers)
    rng.shuffle(postcards)
    manual = stickers[:n_sticker] + postcards[:n_postcard]
    for i, q in enumerate(manual, start=1):
        q = dict(q)
        q["manual_idx"] = i
        manual[i - 1] = q
    return manual


def main():
    parser = argparse.ArgumentParser(description="Build evaluation test query set.")
    parser.add_argument("--dataset-root",         default=cfg.DATASET_ROOT)
    parser.add_argument("--max-sticker-queries",  type=int, default=100)
    parser.add_argument("--max-postcard-queries", type=int, default=30)
    parser.add_argument("--max-query-len",        type=int, default=25)
    parser.add_argument("--manual-sticker",       type=int, default=30)
    parser.add_argument("--manual-postcard",      type=int, default=10)
    parser.add_argument("--seed",                 type=int, default=42)
    parser.add_argument("--output",               default=cfg.TEST_QUERIES_FILE)
    parser.add_argument("--manual-output",        default=cfg.MANUAL_QUERIES_FILE)
    args = parser.parse_args()

    print("Building sticker queries from labeled_queries...")
    sticker_qs = build_sticker_queries(
        args.dataset_root,
        args.max_sticker_queries,
        args.max_query_len,
    )
    print(f"  -> {len(sticker_qs)} sticker queries")

    print("Building postcard proxy queries (paraphrased OCR, 2–3 words)...")
    postcard_qs = build_postcard_queries(
        args.dataset_root,
        args.max_postcard_queries,
        args.seed,
    )
    print(f"  -> {len(postcard_qs)} postcard queries")

    all_queries = sticker_qs + postcard_qs
    print(f"\nTotal: {len(all_queries)} queries")

    print("\nTop sticker queries (by #relevant):")
    for q in sticker_qs[:10]:
        print(f"  '{q['query']}'  ->  {q['n_relevant']} stickers")

    print("\nSample postcard queries (paraphrase vs OCR):")
    for q in postcard_qs[:8]:
        print(f"  query: {q['query']!r}  |  ocr: {q.get('ocr_text', '')!r}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(all_queries, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {output_path}  ({len(all_queries)} queries)")

    manual = build_manual_subset(
        sticker_qs, postcard_qs,
        args.manual_sticker, args.manual_postcard,
        args.seed,
    )
    manual_path = Path(args.manual_output)
    with manual_path.open("w", encoding="utf-8") as f:
        json.dump(manual, f, ensure_ascii=False, indent=2)
    print(f"Saved manual subset: {manual_path}  ({len(manual)} queries)")


if __name__ == "__main__":
    main()
