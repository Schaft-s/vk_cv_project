"""
Сохранение и показ сетки результатов поиска (ранг на каждой ячейке).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Protocol

import matplotlib
from matplotlib.gridspec import GridSpec
from stage_2.image_loader import load_image, load_image_reason


class _GridResult(Protocol):
    image_file: str
    item_type: str
    emotion_class: str

_HAS_DISPLAY = True
try:
    import matplotlib.pyplot as plt

    plt.figure()
    plt.close()
except Exception:
    _HAS_DISPLAY = False
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt


def _cell_title(rank: int, r: _GridResult) -> str:
    parts = [f"#{rank}"]
    if r.item_type:
        parts.append(r.item_type[:8])
    if r.emotion_class and r.emotion_class not in ("", "neutral"):
        parts.append(r.emotion_class[:10])
    return " ".join(parts)


def _grid_shape(n: int) -> tuple[int, int]:
    if n <= 0:
        return 1, 1
    if n <= 6:
        return 3, (n + 2) // 3
    if n <= 10:
        return 5, 2
    cols = 5
    return cols, (n + cols - 1) // cols


def open_with_system_viewer(path: Path) -> None:
    import subprocess

    try:
        if sys.platform == "win32":
            os.startfile(str(path))
        elif sys.platform == "darwin":
            subprocess.run(["open", str(path)], check=False)
        else:
            subprocess.run(["xdg-open", str(path)], check=False)
    except Exception:
        pass


def save_results_grid(
    results: list[Any],
    query: str,
    dataset_root: str,
    save_path: Path,
    *,
    show: bool = True,
    open_if_no_display: bool = True,
    bad_ranks: set[int] | None = None,
) -> Path:
    """
    Render top results to PNG. Optionally show a blocking matplotlib window.
    If no GUI backend, can open the file with the OS viewer.
    """
    n = len(results)
    cols, rows = _grid_shape(n)
    bad_ranks = bad_ranks or set()

    fig = plt.figure(figsize=(cols * 2.8, rows * 2.8 + 0.8))
    fig.suptitle(f'"{query}"', fontsize=11, y=0.98)
    gs = GridSpec(rows, cols, figure=fig, hspace=0.35, wspace=0.08)

    for i in range(n):
        r = results[i]
        rank = i + 1
        ax = fig.add_subplot(gs[i // cols, i % cols])
        img, err = load_image_reason(r.image_file, dataset_root)
        if img is not None:
            ax.imshow(img, interpolation="nearest")
        else:
            label = err or "no image"
            ax.text(
                0.5, 0.5, label,
                ha="center", va="center",
                transform=ax.transAxes, fontsize=7,
            )
        title = _cell_title(rank, r)
        if rank in bad_ranks:
            title += "  X"
        ax.set_title(title, fontsize=7, pad=2)
        for spine in ax.spines.values():
            spine.set_edgecolor("red" if rank in bad_ranks else "black")
            spine.set_linewidth(2.5 if rank in bad_ranks else 0.8)
        ax.set_xticks([])
        ax.set_yticks([])

    for i in range(n, rows * cols):
        ax = fig.add_subplot(gs[i // cols, i % cols])
        ax.axis("off")

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=120, bbox_inches="tight")

    if show and _HAS_DISPLAY:
        try:
            plt.show(block=True)
        except Exception:
            if open_if_no_display:
                open_with_system_viewer(save_path)
    elif open_if_no_display:
        open_with_system_viewer(save_path)

    plt.close(fig)
    return save_path
