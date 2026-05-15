"""
Create a Nature-style machine learning workflow figure.

Run from the project folder with:
    python nature_style_workflow.py
"""

from __future__ import annotations

import os
from pathlib import Path


FIGURE_DIR = Path("figures")
OUTPUT_STEM = "nature_style_ml_workflow"
MPLCONFIGDIR = Path.cwd() / ".matplotlib"
MPLCONFIGDIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def add_box(
    ax: plt.Axes,
    xy: tuple[float, float],
    width: float,
    height: float,
    title: str,
    lines: list[str],
    facecolor: str = "#f7f7f7",
    edgecolor: str = "#333333",
) -> None:
    """Add a rounded workflow box with a bold title and compact labels."""
    x, y = xy
    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.035",
        linewidth=1.15,
        edgecolor=edgecolor,
        facecolor=facecolor,
        mutation_aspect=1,
    )
    ax.add_patch(box)

    ax.text(
        x + width / 2,
        y + height - 0.055,
        title,
        ha="center",
        va="top",
        fontsize=10.8,
        fontweight="bold",
        color="#111111",
    )

    line_height = 0.038
    start_y = y + height - 0.115
    for i, line in enumerate(lines):
        ax.text(
            x + width / 2,
            start_y - i * line_height,
            line,
            ha="center",
            va="top",
            fontsize=8.9,
            color="#222222",
        )


def add_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    color: str = "#444444",
    rad: float = 0.0,
) -> None:
    """Add a clean arrow between workflow boxes."""
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=13,
        linewidth=1.2,
        color=color,
        shrinkA=5,
        shrinkB=5,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arrow)


def add_section_label(ax: plt.Axes, text: str, xy: tuple[float, float]) -> None:
    """Add a small uppercase section label."""
    ax.text(
        xy[0],
        xy[1],
        text.upper(),
        ha="left",
        va="center",
        fontsize=8.4,
        fontweight="bold",
        color="#666666",
    )


def build_workflow_figure() -> plt.Figure:
    """Build the complete workflow diagram using only Matplotlib."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    fig, ax = plt.subplots(figsize=(12.2, 7.0), dpi=600)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Restrained palette for a clean scientific manuscript style.
    grey = "#f6f6f6"
    pale_blue = "#eef4f8"
    pale_green = "#eff6f1"
    pale_gold = "#f7f3e8"
    pale_rose = "#f8eeee"
    dark = "#2f2f2f"

    ax.text(
        0.5,
        0.965,
        "Machine learning workflow for bulk modulus prediction",
        ha="center",
        va="top",
        fontsize=16,
        fontweight="bold",
        color="#111111",
    )
    ax.text(
        0.5,
        0.925,
        "XYZ Heusler compounds | atomic descriptors | regression model comparison",
        ha="center",
        va="top",
        fontsize=10.2,
        color="#555555",
    )

    box_w = 0.205
    box_h = 0.205
    small_h = 0.17

    positions = {
        "dataset": (0.055, 0.625),
        "preprocess": (0.315, 0.625),
        "split": (0.575, 0.625),
        "models": (0.055, 0.295),
        "optimise": (0.315, 0.295),
        "evaluate": (0.575, 0.295),
        "outputs": (0.81, 0.43),
    }

    add_section_label(ax, "Input", (0.055, 0.865))
    add_box(
        ax,
        positions["dataset"],
        box_w,
        box_h,
        "Dataset",
        [
            "880 XYZ compounds",
            "28 descriptors",
            "target: K_GPa",
        ],
        facecolor=pale_blue,
        edgecolor=dark,
    )

    add_section_label(ax, "Preparation", (0.315, 0.865))
    add_box(
        ax,
        positions["preprocess"],
        box_w,
        box_h,
        "Preprocessing",
        [
            "missing values",
            "duplicates",
            "numeric conversion",
            "target separation",
            "correlation filtering",
        ],
        facecolor=grey,
        edgecolor=dark,
    )

    add_section_label(ax, "Validation", (0.575, 0.865))
    add_box(
        ax,
        positions["split"],
        box_w,
        small_h,
        "Data splitting",
        [
            "train/test split",
            "CV on training set",
            "fixed random seed",
        ],
        facecolor=pale_green,
        edgecolor=dark,
    )

    add_section_label(ax, "Learning", (0.055, 0.535))
    add_box(
        ax,
        positions["models"],
        box_w,
        0.245,
        "Models",
        [
            "GBDT | XGBoost",
            "Random Forest | LightGBM",
            "SVR: RBF, linear, poly",
            "Lasso | Ridge",
            "Neural Network",
        ],
        facecolor=grey,
        edgecolor=dark,
    )

    add_box(
        ax,
        positions["optimise"],
        box_w,
        small_h,
        "Optimisation",
        [
            "GridSearchCV or",
            "RandomizedSearchCV",
            "5-fold CV",
        ],
        facecolor=pale_gold,
        edgecolor=dark,
    )

    add_box(
        ax,
        positions["evaluate"],
        box_w,
        small_h,
        "Evaluation",
        [
            "R2",
            "RMSE | MAE",
            "CV R2 mean +/- std",
        ],
        facecolor=pale_rose,
        edgecolor=dark,
    )

    add_section_label(ax, "Deliverables", (0.81, 0.705))
    add_box(
        ax,
        positions["outputs"],
        0.15,
        0.275,
        "Outputs",
        [
            "best model",
            "performance table",
            "predicted vs actual",
            "residual plots",
            "feature importance",
            "correlation heatmap",
        ],
        facecolor="#ffffff",
        edgecolor=dark,
    )

    # Main workflow arrows.
    add_arrow(ax, (0.26, 0.728), (0.315, 0.728))
    add_arrow(ax, (0.52, 0.728), (0.575, 0.728))
    add_arrow(ax, (0.678, 0.625), (0.158, 0.54), rad=0.15)
    add_arrow(ax, (0.26, 0.417), (0.315, 0.417))
    add_arrow(ax, (0.52, 0.417), (0.575, 0.417))
    add_arrow(ax, (0.78, 0.43), (0.81, 0.535))

    # Light visual emphasis around leakage prevention.
    ax.plot([0.36, 0.74], [0.595, 0.595], color="#b8b8b8", linewidth=0.8)
    ax.text(
        0.55,
        0.575,
        "K_GPa used only as y",
        ha="center",
        va="center",
        fontsize=8.6,
        color="#555555",
    )

    ax.text(
        0.055,
        0.08,
        "Feature filtering is computed only among input descriptors; the target is excluded from all transformations and model inputs.",
        ha="left",
        va="center",
        fontsize=8.7,
        color="#555555",
    )

    return fig


def main() -> None:
    """Save the workflow figure as PNG, PDF, and SVG."""
    FIGURE_DIR.mkdir(exist_ok=True)
    fig = build_workflow_figure()

    png_path = FIGURE_DIR / f"{OUTPUT_STEM}.png"
    pdf_path = FIGURE_DIR / f"{OUTPUT_STEM}.pdf"
    svg_path = FIGURE_DIR / f"{OUTPUT_STEM}.svg"

    fig.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")
    print(f"Saved {svg_path}")


if __name__ == "__main__":
    main()
