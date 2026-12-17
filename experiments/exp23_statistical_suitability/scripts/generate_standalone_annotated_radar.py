"""
generate_standalone_annotated_radar.py
======================================
Generates a compact, high-readability, ZERO-OVERLAP standalone radar chart:
  - Designed for clean legibility even when scaled to a single journal column.
  - Large bold fonts (11-15.5 pt) on a compact ~8.5" x 8.4" canvas.
  - Explicitly names all 9 averaged benchmark datasets in the subtitle.
  - Includes direction arrows: (↑) higher value desired, (↓) lower error/drift desired.
  - Pure radar chart only (no table).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "experiments", "exp23_statistical_suitability", "plots", "radar_spider_charts")
SDP_FIGS = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "results", "figures")

os.makedirs(OUT_DIR, exist_ok=True)

DATA = [
    {
        "Method": "Augmented",
        "Label": "Augmented (Jitter/Mixup)",
        "Color": "#8c8c8c",
        "Style": ":",
        "Width": 2.0,
        "Fill": False,
        "Scores": [0.636, 0.555, 0.482, 0.800, 0.898]
    },
    {
        "Method": "DeepSMOTE",
        "Label": "DeepSMOTE (Denchev et al.)",
        "Color": "#4a4a4a",
        "Style": "--",
        "Width": 2.2,
        "Fill": False,
        "Scores": [0.641, 0.268, 0.485, 0.623, 0.785]
    },
    {
        "Method": "Faithful RAE",
        "Label": "Faithful RAE (Mondal et al.)",
        "Color": "#1a1a1a",
        "Style": "-.",
        "Width": 2.2,
        "Fill": False,
        "Scores": [0.665, 0.301, 0.296, 0.099, 0.910]
    },
    {
        "Method": "M1: Euclidean",
        "Label": "M1: Euclidean (Ours)",
        "Color": "#1f77b4",
        "Style": "-",
        "Width": 2.2,
        "Fill": False,
        "Scores": [0.627, 0.533, 0.345, 0.729, 0.791]
    },
    {
        "Method": "M2: Cosine",
        "Label": "M2: Cosine SLERP (Ours)",
        "Color": "#d95f02",
        "Style": "-",
        "Width": 2.2,
        "Fill": False,
        "Scores": [0.690, 0.478, 0.397, 0.675, 0.828]
    },
    {
        "Method": "M3: Perpendicular",
        "Label": "M3: Perpendicular (Ours)",
        "Color": "#1b9e77",
        "Style": "-",
        "Width": 2.2,
        "Fill": False,
        "Scores": [0.651, 0.676, 0.360, 0.667, 0.837]
    },
    {
        "Method": "M4: Cosine-Perp.",
        "Label": "M4: Cosine–Perp. (Proposed)",
        "Color": "#5e4fa2",
        "Style": "-",
        "Width": 3.4,
        "Fill": True,
        "FillColor": "#5e4fa2",
        "FillAlpha": 0.16,
        "Scores": [0.743, 0.781, 0.381, 0.653, 0.786]
    }
]

# Compact, multi-line spoke labels so font can be large without expanding canvas width
DETAILED_LABELS = [
    "Variance Fidelity (↑)\n(F ≈ 1.00 | |F − 1.0| ↓)",
    "Intrinsic Dim. (↑)\n(d_int ↑ > 4.0)",
    "Drift Stability (↑)\n(PSI ↓ < 0.10)",
    "Adversarial Fidelity (↑)\n(AUC ≈ 0.50 | |Δ| ↓)",
    "Class Separability (↑)\n(Fisher F₁ ↑)"
]


def main():
    fig = plt.figure(figsize=(8.8, 8.8), dpi=300, facecolor="#ffffff")

    # Large, bold header fitting tightly within the 8.8" width
    fig.suptitle(
        "Cross-Dataset Statistical Suitability Profile",
        fontsize=16.5, fontweight="bold", color="#003366", y=0.98
    )
    fig.text(
        0.5, 0.938,
        "Mean Across 9 Benchmarks: CarDD, EuroSAT_RGB, CIFAR10,\nGTSRB, Caltech101, Cats_Dogs, Flowers17, MNIST, Fashion_MNIST",
        ha="center", va="top", fontsize=10.8, fontweight="medium", color="#1e293b", linespacing=1.25
    )
    fig.text(
        0.5, 0.875,
        "Green Band (0.75–1.00) = Optimal  |  ↑ Higher desired  |  ↓ Lower drift/error desired",
        ha="center", va="top", fontsize=10.0, fontweight="bold", color="#166534",
        bbox=dict(boxstyle="round,pad=0.32", fc="#f0fdf4", ec="#86efac", lw=1.0)
    )

    # Centered polar axis
    ax = fig.add_axes([0.19, 0.21, 0.62, 0.55], polar=True)

    num_vars = len(DETAILED_LABELS)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(
        DETAILED_LABELS,
        fontsize=12.0, fontweight="bold", color="#0f172a", linespacing=1.25
    )
    ax.tick_params(axis="x", pad=12)

    alignments = [
        ("center", "bottom"),  # 0 deg (top)
        ("left", "center"),    # 72 deg (upper-right)
        ("left", "top"),       # 144 deg (lower-right)
        ("right", "top"),      # 216 deg (lower-left)
        ("right", "center"),   # 288 deg (upper-left)
    ]
    for lbl, (ha_val, va_val) in zip(ax.get_xticklabels(), alignments):
        lbl.set_horizontalalignment(ha_val)
        lbl.set_verticalalignment(va_val)

    ax.set_ylim(0.0, 1.08)
    ax.set_autoscale_on(False)
    ax.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels(
        ["0.25", "0.50", "0.75", "1.00"],
        fontsize=10.0, color="#1e293b", fontweight="bold"
    )
    ax.set_rlabel_position(16)
    for rlbl in ax.get_yticklabels():
        rlbl.set_bbox(dict(boxstyle="round,pad=0.14", fc="#ffffff", ec="none", alpha=0.90))

    # Optimal zone green tint (0.75 - 1.00)
    theta_fill = np.linspace(0, 2 * np.pi, 180)
    ax.fill_between(theta_fill, 0.75, 1.00, color="#dcfce7", alpha=0.55, zorder=1, label="_nolegend_")

    ax.grid(color="#cbd5e1", linestyle="-", linewidth=1.0, alpha=0.9)
    ax.spines["polar"].set_color("#475569")
    ax.spines["polar"].set_linewidth(1.3)

    for item in DATA:
        vals = item["Scores"] + item["Scores"][:1]
        ax.plot(
            angles, vals,
            color=item["Color"],
            linestyle=item["Style"],
            linewidth=item["Width"],
            label=item["Label"],
            zorder=8 if item["Fill"] else 4
        )
        if item["Fill"]:
            ax.fill(angles, vals, color=item["FillColor"], alpha=item["FillAlpha"], zorder=7)
            ax.scatter(angles[:-1], item["Scores"], color=item["Color"], s=60, zorder=9)

    # Large, legible external callout badges cleanly outside the 1.05 ring
    ax.annotate(
        "M4 Peak: 0.781 ↑\n(d_int = 4.31 ↑)",
        xy=(angles[1], 0.781),
        xytext=(np.deg2rad(42), 1.38),
        fontsize=10.2, fontweight="bold", color="#4c1d95",
        ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color="#5e4fa2", lw=1.7, connectionstyle="arc3,rad=-0.12"),
        bbox=dict(boxstyle="round,pad=0.35", fc="#f5f3ff", ec="#5e4fa2", lw=1.3),
        annotation_clip=False,
        zorder=10
    )

    ax.annotate(
        "DeepSMOTE: 0.268\n(1D Collapse)",
        xy=(angles[1], 0.268),
        xytext=(np.deg2rad(108), 1.44),
        fontsize=10.0, fontweight="bold", color="#1e293b",
        ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.5, connectionstyle="arc3,rad=0.14"),
        bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#64748b", lw=1.1),
        annotation_clip=False,
        zorder=10
    )

    ax.annotate(
        "Faithful RAE: 0.099\n(AUC = 0.963 Fake)",
        xy=(angles[3], 0.099),
        xytext=(np.deg2rad(180), 1.28),
        fontsize=10.0, fontweight="bold", color="#991b1b",
        ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color="#b91c1c", lw=1.7, connectionstyle="arc3,rad=-0.15"),
        bbox=dict(boxstyle="round,pad=0.35", fc="#fef2f2", ec="#b91c1c", lw=1.2),
        annotation_clip=False,
        zorder=10
    )

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=2,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=10.8,
        columnspacing=1.4,
        handlelength=2.4
    )

    out_png = os.path.join(OUT_DIR, "Figure_Standalone_Detailed_Master_Radar.png")
    out_pdf = os.path.join(OUT_DIR, "Figure_Standalone_Detailed_Master_Radar.pdf")
    out_jpeg = os.path.join(OUT_DIR, "Figure_Standalone_Detailed_Master_Radar.jpeg")
    plt.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.savefig(out_pdf, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close()

    from PIL import Image
    Image.open(out_png).convert("RGB").save(out_jpeg, "JPEG", quality=95, dpi=(300, 300))

    print("Saved high-readability standalone radar chart:")
    print(" ", out_png)
    print(" ", out_pdf)
    print(" ", out_jpeg)

    try:
        import shutil
        os.makedirs(SDP_FIGS, exist_ok=True)
        shutil.copy2(out_png, os.path.join(SDP_FIGS, "Figure_Standalone_Detailed_Master_Radar.png"))
        shutil.copy2(out_pdf, os.path.join(SDP_FIGS, "Figure_Standalone_Detailed_Master_Radar.pdf"))
        shutil.copy2(out_jpeg, os.path.join(SDP_FIGS, "Figure_Standalone_Detailed_Master_Radar.jpeg"))
        print("Copied to:", SDP_FIGS)
    except Exception as e:
        print("Copy skipped:", e)


if __name__ == "__main__":
    main()
