"""
Генерация стикера через OpenRouter (без поиска).

  export OPENROUTER_API_KEY=...
  python stage_2/demo_generate.py
"""
import argparse
import re
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from stage_2 import config as cfg
from stage_2.generate import generate_sticker
from stage_2.result_grid import open_with_system_viewer


def _safe_filename(text: str, max_len: int = 48) -> str:
    s = re.sub(r"[^\w\-]+", "_", text.lower()).strip("_")
    return (s[:max_len] if s else "query")


def _show_sticker(img, query: str, path: Path, *, show: bool) -> None:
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


def demo_loop(save_dir: Path, *, show: bool):
    save_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n  Gen URL  : {cfg.GEN_URL}")
    print(f"  Gen model: {cfg.GEN_MODEL}")
    print(f"  Output   : {save_dir.resolve()}")
    print("  Type 'quit' or Ctrl-C to exit.\n")

    while True:
        try:
            query = input("Prompt: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit", "q"):
            print("Bye.")
            break

        ts = str(int(time.time()))
        out_path = save_dir / f"{ts}_{_safe_filename(query)}.png"

        print("  Generating...")
        t0 = time.time()
        try:
            img = generate_sticker(query)
        except Exception as e:
            print(f"  ERROR: {e}")
            traceback.print_exc()
            print()
            continue

        elapsed = round(time.time() - t0, 1)
        img.save(out_path, format="PNG")
        print(f"  Done in {elapsed}s -> {out_path}")
        _show_sticker(img, query, out_path, show=show)
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Interactive generation demo — OpenRouter + background removal.",
    )
    parser.add_argument("--save-dir", default=cfg.DEMO_GENERATE_DIR)
    parser.add_argument("--no-show", action="store_true", help="Save PNG; open with OS viewer.")
    args = parser.parse_args()

    cfg.require_openrouter_api_key()

    print("=" * 50)
    print("   Generate demo  (OpenRouter only)")
    print("=" * 50)

    demo_loop(Path(args.save_dir), show=not args.no_show)


if __name__ == "__main__":
    main()
