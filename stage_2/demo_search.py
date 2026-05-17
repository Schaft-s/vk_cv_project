"""
Интерактивный поиск: запрос → сетка top-K в outputs_stage2/demo_search/.

  python stage_2/demo_search.py --variant 2
  python stage_2/demo_search.py --generate   # ещё и OpenRouter-стикер
"""
import argparse
import re
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from stage_2 import config as cfg
from stage_2.qdrant_utils import describe_qdrant_backend
from stage_2.result_grid import open_with_system_viewer, save_results_grid
from stage_2.search import Retriever


def _safe_filename(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^\w\-]+", "_", text.lower()).strip("_")
    return (s[:max_len] if s else "query")


def _grid_path(save_dir: Path, query: str, ts: str) -> Path:
    return save_dir / f"{ts}_{_safe_filename(query)}.png"


def _show_generated(img, query: str, path: Path, *, show: bool) -> None:
    print(f"  [gen] Saved: {path}")
    if show:
        try:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(4, 4))
            fig.suptitle(f'Generated: "{query}"', fontsize=11)
            ax.imshow(img)
            ax.axis("off")
            fig.savefig(path, dpi=120, bbox_inches="tight")
            plt.show(block=True)
            plt.close(fig)
        except Exception:
            open_with_system_viewer(path)
    else:
        open_with_system_viewer(path)


def demo_loop(
    *,
    variant: int,
    top_k: int,
    dataset_root: str,
    save_dir: Path,
    qdrant_mode: str,
    qdrant_storage: str,
    qdrant_url: str,
    with_generate: bool,
    show_grid: bool,
    open_grid: bool,
):
    print(f"\n  Variant : V{variant}")
    print(f"  Top-K   : {top_k}")
    print(f"  Qdrant  : {describe_qdrant_backend()}")
    print(f"  Output  : {save_dir.resolve()}")
    print(f"  Generate: {'on (--generate)' if with_generate else 'off (pass --generate to enable)'}")
    print("  Type 'quit' or Ctrl-C to exit.\n")

    retriever = Retriever(
        qdrant_mode=qdrant_mode,
        qdrant_storage=qdrant_storage,
        qdrant_url=qdrant_url,
    )
    search_fn = {
        1: retriever.search_v1,
        2: retriever.search_v2,
        3: retriever.search_v3,
    }[variant]

    save_dir.mkdir(parents=True, exist_ok=True)

    while True:
        try:
            query = input("Query: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("Bye.")
            break

        ts = str(int(time.time()))
        grid_path = _grid_path(save_dir, query, ts)

        print("  [search] Searching...")
        t0 = time.time()
        try:
            results = search_fn(query, top_k=top_k)
        except Exception as e:
            print(f"  [search] ERROR: {e}")
            traceback.print_exc()
            continue
        elapsed = round((time.time() - t0) * 1000)
        print(f"  [search] {len(results)} results in {elapsed} ms")

        if not results:
            print("  No results.")
            print()
            continue

        print(f"  [search] Saving grid -> {grid_path}")
        save_results_grid(
            results,
            query,
            dataset_root,
            grid_path,
            show=show_grid,
            open_if_no_display=open_grid,
        )
        if show_grid:
            print("  (close the image window to continue)")

        for rank, r in enumerate(results, start=1):
            cap = (r.caption_1sent or "").replace("\n", " ")[:60]
            print(f"    {rank:2d}. [{r.item_type:8s}] score={r.score:.3f}  {cap}")

        if with_generate:
            from stage_2.generate import generate_sticker

            print("  [gen] Generating sticker...")
            try:
                img = generate_sticker(query)
                gen_path = save_dir / f"{ts}_{_safe_filename(query)}_generated.png"
                img.save(gen_path, format="PNG")
                _show_generated(img, query, gen_path, show=show_grid)
            except Exception as e:
                print(f"  [gen] ERROR: {e}")
                traceback.print_exc()

        print()


def main():
    parser = argparse.ArgumentParser(
        description="Interactive search demo — top-K grid in outputs_stage2/demo_search.",
    )
    parser.add_argument("--variant", type=int, default=2, choices=[1, 2, 3])
    parser.add_argument("--with-rerank", action="store_true", help="Allow variant 3.")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--dataset-root", default=cfg.DATASET_ROOT)
    parser.add_argument("--qdrant-mode", default=cfg.QDRANT_MODE, choices=["local", "server"])
    parser.add_argument("--qdrant-storage", default=cfg.QDRANT_STORAGE)
    parser.add_argument("--qdrant-url", default=cfg.QDRANT_URL)
    parser.add_argument("--save-dir", default=cfg.DEMO_SEARCH_DIR)
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Also generate a sticker via OpenRouter after search (optional combined demo).",
    )
    parser.add_argument("--no-show", action="store_true", help="Save PNG only; open with OS viewer.")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open PNG without GUI.")
    args = parser.parse_args()

    allow_rerank = cfg.ENABLE_RERANK or args.with_rerank
    if args.variant == 3 and not allow_rerank:
        raise SystemExit(
            "Variant 3 is disabled. Use --with-rerank or ENABLE_RERANK=1."
        )
    if args.generate:
        cfg.require_openrouter_api_key()

    print("=" * 50)
    print("   Search demo  (retrieval only)")
    print("=" * 50)
    if args.generate:
        print(f"  Gen URL : {cfg.GEN_URL}")

    demo_loop(
        variant=args.variant,
        top_k=args.top_k,
        dataset_root=args.dataset_root,
        save_dir=Path(args.save_dir),
        qdrant_mode=args.qdrant_mode,
        qdrant_storage=args.qdrant_storage,
        qdrant_url=args.qdrant_url,
        with_generate=args.generate,
        show_grid=not args.no_show,
        open_grid=not args.no_open,
    )


if __name__ == "__main__":
    main()
