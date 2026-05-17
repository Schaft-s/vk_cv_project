"""
Ручная проверка выдачи: top-K на запрос, отмечаете нерелевантные ранги.

Метрика — Precision@10 по вашему суждению (без labeled_queries).
Сетки: outputs_stage2/manual_grids/, сессия: manual_validation.json

  python stage_2/manual_validate.py --variant 2 --resume
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from stage_2 import config as cfg
from stage_2.result_grid import save_results_grid
from stage_2.search import Retriever, SearchResult
from stage_2.qdrant_utils import describe_qdrant_backend


def _parse_bad_ranks(text, top_k):
    """Список плохих рангов (1-based) или None при skip/quit."""
    text = text.strip().lower()
    if text in ("", "ok", "y", "yes", "0"):
        return []
    if text in ("s", "skip"):
        return None
    if text in ("q", "quit", "exit"):
        raise KeyboardInterrupt
    ranks = []
    for part in re.split(r"[\s,;]+", text):
        if not part:
            continue
        if not part.isdigit():
            raise ValueError(f"not a rank: {part!r}")
        r = int(part)
        if r < 1 or r > top_k:
            raise ValueError(f"rank {r} out of range 1..{top_k}")
        ranks.append(r)
    return sorted(set(ranks))


def _short_id(item_id: str) -> str:
    if ":" in item_id:
        return item_id.split(":", 1)[1][-12:]
    return item_id[-12:]


def _safe_filename(text: str, max_len: int = 40) -> str:
    s = re.sub(r"[^\w\-]+", "_", text.lower()).strip("_")
    return (s[:max_len] if s else "query")


def _grid_path(save_dir: Path, manual_idx: int, query_text: str) -> Path:
    return save_dir / f"q{manual_idx:02d}_{_safe_filename(query_text)}.png"


def _format_result(rank: int, r: SearchResult, dataset_root: str) -> str:
    cap = (r.caption_1sent or "").replace("\n", " ")[:72]
    ocr = (r.ocr_text or "").replace("\n", " ")[:40]
    extra = f" | ocr: {ocr}" if ocr else ""
    line = (
        f"  {rank:2d}. [{r.item_type:8s}] score={r.score:6.3f}  "
        f"id=..{_short_id(r.item_id)}  {cap}{extra}"
    )
    return line


def _precision_at_k(n_bad: int, k: int) -> float:
    return round((k - n_bad) / k, 4) if k > 0 else 0.0


def _summarize(records: list[dict], top_k: int) -> dict:
    judged = [r for r in records if r.get("judged") and not r.get("skipped")]
    skipped = sum(1 for r in records if r.get("skipped"))
    by_type: dict[str, list[dict]] = {}
    for r in judged:
        by_type.setdefault(r["query_type"], []).append(r)

    def _group_metrics(rows: list[dict]) -> dict:
        if not rows:
            return {"n": 0}
        precs = [r["precision_at_k"] for r in rows]
        bads = [r["n_bad"] for r in rows]
        return {
            "n":           len(rows),
            "precision@k": round(sum(precs) / len(precs), 4),
            "avg_bad":     round(sum(bads) / len(bads), 2),
            "all_relevant": sum(1 for r in rows if r["n_bad"] == 0),
        }

    overall = _group_metrics(judged)
    overall["skipped"] = skipped
    overall["top_k"] = top_k

    return {
        "overall": overall,
        "by_type": {t: _group_metrics(rows) for t, rows in by_type.items()},
    }


def _print_summary(summary: dict):
    print("\n" + "=" * 56)
    print("MANUAL VALIDATION SUMMARY")
    print("=" * 56)
    ov = summary["overall"]
    print(
        f"  Judged: {ov.get('n', 0)}  |  skipped: {ov.get('skipped', 0)}  |  "
        f"top_k={ov.get('top_k', '?')}"
    )
    if ov.get("n", 0) > 0:
        print(
            f"  Precision@{ov['top_k']}: {ov['precision@k']:.4f}  "
            f"(avg {ov['avg_bad']:.1f} bad / query, "
            f"{ov['all_relevant']} queries with 0 bad)"
        )
    for qtype, m in summary.get("by_type", {}).items():
        if m.get("n", 0) == 0:
            continue
        print(
            f"  [{qtype}] n={m['n']}  precision@{summary['overall']['top_k']}"
            f"={m['precision@k']:.4f}  avg_bad={m['avg_bad']:.2f}"
        )
    print("=" * 56)


def _load_session(path: Path) -> dict | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_session(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _session_payload(
    *,
    variant: int,
    top_k: int,
    save_dir: str,
    records: list[dict],
    next_idx: int,
    finished: bool = False,
) -> dict:
    return {
        "variant":    variant,
        "top_k":      top_k,
        "grids_dir":  save_dir,
        "next_idx":   next_idx,
        "records":    records,
        "summary":    _summarize(records, top_k),
        "finished":   finished,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def run_validation(
    queries: list[dict],
    retriever: Retriever,
    variant: int,
    top_k: int,
    dataset_root: str,
    output_path: Path,
    grids_dir: Path,
    resume: bool,
    show_grid: bool,
    open_grid: bool,
):
    search_fn = {
        1: retriever.search_v1,
        2: retriever.search_v2,
        3: retriever.search_v3,
    }[variant]

    session = _load_session(output_path) if resume else None
    records: list[dict] = []
    start_idx = 0

    if session:
        records = session.get("records", [])
        start_idx = session.get("next_idx", 0)
        if start_idx >= len(queries):
            print("Session already complete.")
            summary = _summarize(records, top_k)
            _print_summary(summary)
            return
        print(f"Resuming from query {start_idx + 1}/{len(queries)}")

    grids_dir.mkdir(parents=True, exist_ok=True)
    total = len(queries)
    n_sticker = sum(1 for q in queries if q["query_type"] == "sticker_label")
    n_postcard = total - n_sticker

    print(f"\nManual validation: {total} queries ({n_sticker} sticker, {n_postcard} postcard)")
    print(f"Variant V{variant}, top-{top_k}")
    print(f"Result grids: {grids_dir.resolve()}")
    print(
        "For each query: view grid -> Enter = all OK | ranks = bad (e.g. 2 5) | s = skip | q = quit\n"
    )

    try:
        for idx in range(start_idx, total):
            qmeta = queries[idx]
            query_text = qmeta["query"]
            qtype = qmeta["query_type"]
            manual_idx = qmeta.get("manual_idx", idx + 1)
            grid_path = _grid_path(grids_dir, manual_idx, query_text)

            print("-" * 56)
            print(f"[{manual_idx}/{total}]  {qtype}  |  query: \"{query_text}\"")
            if qmeta.get("ocr_text"):
                print(f"  (OCR on card: {qmeta['ocr_text']!r})")
            gt_n = qmeta.get("n_relevant") or len(qmeta.get("relevant_ids") or [])
            if gt_n:
                print(f"  (auto-label has {gt_n} relevant -- ignore if you disagree)")

            t0 = time.time()
            try:
                results = search_fn(query_text, top_k=top_k)
            except Exception as e:
                print(f"  SEARCH ERROR: {e}")
                records.append({
                    "manual_idx":   manual_idx,
                    "query":        query_text,
                    "query_type":   qtype,
                    "error":        str(e),
                    "judged":       False,
                    "skipped":      True,
                })
                _save_session(
                    output_path,
                    _session_payload(
                        variant=variant,
                        top_k=top_k,
                        save_dir=str(grids_dir),
                        records=records,
                        next_idx=idx + 1,
                    ),
                )
                continue

            elapsed_ms = round((time.time() - t0) * 1000)
            print(f"  {len(results)} results in {elapsed_ms} ms")

            if results:
                print("  Saving grid...", end=" ", flush=True)
                save_results_grid(
                    results,
                    query_text,
                    dataset_root,
                    grid_path,
                    show=show_grid,
                    open_if_no_display=open_grid,
                )
                print(f"OK -> {grid_path}")
                if show_grid:
                    print("  (close the image window to continue in terminal)")
            else:
                print("  No results to show.")

            print()
            for rank, r in enumerate(results, start=1):
                print(_format_result(rank, r, dataset_root))

            while True:
                try:
                    raw = input(
                        f"\nIrrelevant ranks (1-{top_k}), Enter=all OK, s=skip, q=quit: "
                    ).strip()
                except EOFError:
                    raise KeyboardInterrupt

                try:
                    bad_ranks = _parse_bad_ranks(raw, top_k)
                except ValueError as e:
                    print(f"  Invalid input: {e}")
                    continue

                if bad_ranks is None:
                    records.append({
                        "manual_idx": manual_idx,
                        "query":      query_text,
                        "query_type": qtype,
                        "grid_path":  str(grid_path),
                        "skipped":    True,
                        "judged":     False,
                    })
                    break

                n_bad = len(bad_ranks)
                prec = _precision_at_k(n_bad, top_k)

                if bad_ranks and results:
                    save_results_grid(
                        results,
                        query_text,
                        dataset_root,
                        grid_path,
                        show=False,
                        open_if_no_display=False,
                        bad_ranks=set(bad_ranks),
                    )

                records.append({
                    "manual_idx":      manual_idx,
                    "query":           query_text,
                    "query_type":      qtype,
                    "ocr_text":        qmeta.get("ocr_text"),
                    "grid_path":       str(grid_path),
                    "n_bad":           n_bad,
                    "bad_ranks":       bad_ranks,
                    "precision_at_k":  prec,
                    "judged":          True,
                    "skipped":         False,
                    "latency_ms":      elapsed_ms,
                    "retrieved": [
                        {
                            "rank":       rank,
                            "item_id":    r.item_id,
                            "item_type":  r.item_type,
                            "score":      round(r.score, 6),
                            "caption":    (r.caption_1sent or "")[:120],
                            "ocr_text":   (r.ocr_text or "")[:80],
                            "image_file": r.image_file,
                            "bad":        rank in bad_ranks,
                        }
                        for rank, r in enumerate(results, start=1)
                    ],
                })
                print(f"  -> {n_bad} bad -> precision@{top_k} = {prec:.2f}")
                break

            _save_session(
                output_path,
                _session_payload(
                    variant=variant,
                    top_k=top_k,
                    save_dir=str(grids_dir),
                    records=records,
                    next_idx=idx + 1,
                ),
            )

    except KeyboardInterrupt:
        print("\nStopped -- progress saved.")

    summary = _summarize(records, top_k)
    _save_session(
        output_path,
        _session_payload(
            variant=variant,
            top_k=top_k,
            save_dir=str(grids_dir),
            records=records,
            next_idx=len(records),
            finished=len(records) >= total,
        ),
    )
    _print_summary(summary)
    print(f"\nSession: {output_path}")
    print(f"Grids:   {grids_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Manual retrieval validation in terminal.")
    parser.add_argument("--variant",        type=int, default=2, choices=[1, 2, 3])
    parser.add_argument(
        "--with-rerank",
        action="store_true",
        help="Allow variant 3.",
    )
    parser.add_argument("--top-k",          type=int, default=10)
    parser.add_argument("--queries",        default=cfg.MANUAL_QUERIES_FILE)
    parser.add_argument("--dataset-root",   default=cfg.DATASET_ROOT)
    parser.add_argument("--qdrant-mode",    default=cfg.QDRANT_MODE, choices=["local", "server"])
    parser.add_argument("--qdrant-storage", default=cfg.QDRANT_STORAGE)
    parser.add_argument("--qdrant-url",     default=cfg.QDRANT_URL)
    parser.add_argument("--output",         default=cfg.MANUAL_VALIDATION_FILE)
    parser.add_argument("--save-dir",       default=cfg.MANUAL_GRIDS_DIR,
                        help="Directory for per-query result grid PNGs")
    parser.add_argument("--resume",         action="store_true")
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not open matplotlib window; save PNG and open with OS viewer",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Do not auto-open PNG when there is no GUI (only save files)",
    )
    args = parser.parse_args()

    allow_rerank = cfg.ENABLE_RERANK or args.with_rerank
    if args.variant == 3 and not allow_rerank:
        raise SystemExit(
            "Variant 3 is disabled. Use --with-rerank or ENABLE_RERANK=1."
        )

    queries_path = Path(args.queries)
    if not queries_path.exists():
        raise SystemExit(
            f"Manual queries not found: {queries_path}\n"
            "Run:  python stage_2/test_queries.py"
        )
    with queries_path.open("r", encoding="utf-8") as f:
        queries = json.load(f)

    print(f"Loaded {len(queries)} queries from {queries_path}")
    print(f"Qdrant: {describe_qdrant_backend(mode=args.qdrant_mode, storage=args.qdrant_storage, url=args.qdrant_url)}")

    retriever = Retriever(
        qdrant_mode=args.qdrant_mode,
        qdrant_storage=args.qdrant_storage,
        qdrant_url=args.qdrant_url,
    )

    show_grid = not args.no_show
    open_grid = not args.no_open

    run_validation(
        queries=queries,
        retriever=retriever,
        variant=args.variant,
        top_k=args.top_k,
        dataset_root=args.dataset_root,
        output_path=Path(args.output),
        grids_dir=Path(args.save_dir),
        resume=args.resume,
        show_grid=show_grid,
        open_grid=open_grid,
    )


if __name__ == "__main__":
    main()
