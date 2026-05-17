"""
Оценка V1/V2 (и опционально V3) на stage_2/test_queries.json.

Метрики: Recall@1/5/10, MRR@10 — отдельно all / sticker_label / postcard_ocr.
Результаты: outputs_stage2/metrics.json, per_query_vN.json

  python stage_2/evaluate.py --variant all
"""
import argparse
import json
import sys
import time
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
from stage_2 import config as cfg
from stage_2.search import Retriever
from stage_2.qdrant_utils import describe_qdrant_backend


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def recall_at_k(retrieved_ids, relevant_ids, k):
    hits = sum(1 for r in retrieved_ids[:k] if r in relevant_ids)
    return 1.0 if hits > 0 else 0.0


def mrr_at_k(retrieved_ids, relevant_ids, k):
    for rank, r in enumerate(retrieved_ids[:k], start=1):
        if r in relevant_ids:
            return 1.0 / rank
    return 0.0


def compute_metrics(per_query, ks=(1, 5, 10)):
    if not per_query:
        return {}
    result = {}
    for k in ks:
        recalls = [q["recall"][k] for q in per_query]
        result[f"Recall@{k}"] = round(sum(recalls) / len(recalls), 4)
    mrrs = [q["mrr"] for q in per_query]
    result["MRR@10"] = round(sum(mrrs) / len(mrrs), 4)
    result["n_queries"] = len(per_query)
    return result


# ---------------------------------------------------------------------------
# Run one variant
# ---------------------------------------------------------------------------

def run_variant(
    retriever: Retriever,
    queries: list[dict],
    variant: int,
    top_k: int,
) -> list[dict]:
    search_fn = {
        1: retriever.search_v1,
        2: retriever.search_v2,
        3: retriever.search_v3,
    }[variant]

    per_query = []
    for q in tqdm(queries, desc=f"Variant {variant}", ncols=90):
        query_text = q["query"]
        relevant_ids = set(q["relevant_ids"])

        t0 = time.time()
        try:
            results = search_fn(query_text, top_k=top_k)
        except Exception as e:
            per_query.append({
                "query":       query_text,
                "query_type":  q["query_type"],
                "relevant_ids": q["relevant_ids"],
                "retrieved":   [],
                "recall":      {1: 0.0, 5: 0.0, 10: 0.0},
                "mrr":         0.0,
                "latency_ms":  round((time.time() - t0) * 1000),
                "error":       str(e),
            })
            continue

        elapsed_ms = round((time.time() - t0) * 1000)
        retrieved_ids = [r.item_id for r in results]

        per_query.append({
            "query":       query_text,
            "query_type":  q["query_type"],
            "relevant_ids": q["relevant_ids"],
            "retrieved":   [
                {
                    "item_id":    r.item_id,
                    "item_type":  r.item_type,
                    "score":      round(r.score, 6),
                    "caption":    r.caption_1sent[:80],
                    "hit":        r.item_id in relevant_ids,
                }
                for r in results
            ],
            "recall": {
                1:  recall_at_k(retrieved_ids, relevant_ids, 1),
                5:  recall_at_k(retrieved_ids, relevant_ids, 5),
                10: recall_at_k(retrieved_ids, relevant_ids, 10),
            },
            "mrr":        mrr_at_k(retrieved_ids, relevant_ids, 10),
            "latency_ms": elapsed_ms,
        })

    return per_query


# ---------------------------------------------------------------------------
# Print ASCII table
# ---------------------------------------------------------------------------

def print_table(all_metrics: dict):
    col_w = 14
    variants = sorted(all_metrics.keys())
    groups   = ["all", "sticker_label", "postcard_ocr"]
    metrics  = ["Recall@1", "Recall@5", "Recall@10", "MRR@10", "n_queries"]

    header = f"{'Variant':<10}" + "".join(f"{'Group':<{col_w}}" for _ in groups)
    print("\n" + "=" * (10 + col_w * len(groups)))
    print("EVALUATION RESULTS")
    print("=" * (10 + col_w * len(groups)))

    for metric in metrics:
        row_hdr = f"{metric:<10}"
        for group in groups:
            row_hdr += f"  {group:<{col_w-2}}"
        print(row_hdr)

        for v in variants:
            row = f"  V{v:<8}"
            for group in groups:
                val = all_metrics[v].get(group, {}).get(metric, "-")
                row += f"  {str(val):<{col_w-2}}"
            print(row)
        print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval variants.")
    parser.add_argument("--variant",    default="all",
                        help="Which variant to run: 1 | 2 | 3 | all")
    parser.add_argument(
        "--with-rerank",
        action="store_true",
        help="Allow running V3 reranker. By default only V1/V2 are launched.",
    )
    parser.add_argument("--top-k",     type=int, default=10)
    parser.add_argument("--queries",   default=cfg.TEST_QUERIES_FILE)
    parser.add_argument("--qdrant-mode",    default=cfg.QDRANT_MODE, choices=["local", "server"])
    parser.add_argument("--qdrant-storage", default=cfg.QDRANT_STORAGE)
    parser.add_argument("--qdrant-url",     default=cfg.QDRANT_URL)
    parser.add_argument("--outputs",   default=cfg.OUTPUTS_DIR)
    args = parser.parse_args()

    # Determine which variants to run
    allow_rerank = cfg.ENABLE_RERANK or args.with_rerank
    if args.variant == "all":
        variants_to_run = [1, 2] + ([3] if allow_rerank else [])
    else:
        variants_to_run = [int(v) for v in args.variant.split(",")]
        if 3 in variants_to_run and not allow_rerank:
            raise SystemExit(
                "V3 is disabled by default. Use --with-rerank or set ENABLE_RERANK=1."
            )

    # Load queries
    queries_path = Path(args.queries)
    if not queries_path.exists():
        raise SystemExit(
            f"Test queries not found: {queries_path}\n"
            "Run:  python stage_2/test_queries.py"
        )
    with queries_path.open("r", encoding="utf-8") as f:
        queries = json.load(f)
    print(f"Loaded {len(queries)} queries from {queries_path}")

    # Output dir
    out_dir = Path(args.outputs)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Qdrant backend: {describe_qdrant_backend(mode=args.qdrant_mode, storage=args.qdrant_storage, url=args.qdrant_url)}")
    retriever = Retriever(
        qdrant_mode=args.qdrant_mode,
        qdrant_storage=args.qdrant_storage,
        qdrant_url=args.qdrant_url,
    )

    all_metrics: dict[int, dict] = {}

    for v in variants_to_run:
        print(f"\n--- Variant {v} ---")
        per_query = run_variant(retriever, queries, v, args.top_k)

        # Save per-query detail
        detail_path = out_dir / f"per_query_v{v}.json"
        with detail_path.open("w", encoding="utf-8") as f:
            json.dump(per_query, f, ensure_ascii=False, indent=2)
        print(f"Per-query detail: {detail_path}")

        # Aggregate by group
        groups = {
            "all":           per_query,
            "sticker_label": [q for q in per_query if q["query_type"] == "sticker_label"],
            "postcard_ocr":  [q for q in per_query if q["query_type"] == "postcard_ocr"],
        }
        all_metrics[v] = {g: compute_metrics(qs) for g, qs in groups.items()}

        avg_lat = sum(q["latency_ms"] for q in per_query) / max(len(per_query), 1)
        print(f"Average latency: {avg_lat:.0f} ms/query")

    # Save aggregated metrics
    metrics_path = out_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump({"variants": {str(v): all_metrics[v] for v in all_metrics}},
                  f, ensure_ascii=False, indent=2)
    print(f"\nMetrics saved: {metrics_path}")

    print_table(all_metrics)


if __name__ == "__main__":
    main()
