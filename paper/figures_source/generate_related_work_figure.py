r"""
generate_related_work_figure.py
================================
Generates a clean, publication-grade Related Work Taxonomy & Research Gap
diagram for Section 1.1 of the ACM JDIQ (acmsmall) CASPER manuscript.

Saves both PNG (300 DPI), JPEG, and vector PDF to e:\Sem07\SDP\figures\
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "results", "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def draw_mini_icon(ax_fig, rect, kind):
    """Add a clean minimalist geometric schematic inside a card."""
    ax = ax_fig.add_axes(rect)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.4)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#cbd5e1")
        sp.set_linewidth(0.8)
    ax.set_facecolor("#ffffff")

    if kind == "input":
        # Curved non-linear manifold + straight chord crossing into red majority
        t = np.linspace(1.2, 8.8, 60)
        y = 1.1 + 3.0 * np.sin((t - 1.2) / 7.6 * np.pi)
        ax.plot(t, y, color="#2563eb", lw=2.0, alpha=0.85)
        ax.scatter([1.6, 8.4], [1.4, 1.4], color="#1d4ed8", s=34, zorder=4)
        ax.plot([1.6, 8.4], [1.4, 1.4], color="#dc2626", ls="--", lw=1.4, zorder=3)
        ax.scatter([5.0], [1.4], color="#dc2626", marker="X", s=45, zorder=5)
        # Majority cluster inside arc
        rng = np.random.default_rng(7)
        ax.scatter(5.0 + rng.normal(0, 0.7, 14), 2.3 + rng.normal(0, 0.42, 14),
                   color="#ef4444", alpha=0.45, s=14, zorder=2)
        ax.text(5.0, 5.55, "Off-manifold chord", ha="center", va="center",
                fontsize=7.3, color="#b91c1c", fontweight="bold")

    elif kind == "latent":
        # Linearized latent blob, 1D chord repetition + dense parity clutter
        rng = np.random.default_rng(11)
        ax.scatter(7.8 + rng.normal(0, 0.65, 12), 3.3 + rng.normal(0, 0.48, 12),
                   color="#ef4444", alpha=0.45, s=14)
        p1, p2 = (1.6, 1.4), (4.6, 3.6)
        ax.scatter([p1[0], p2[0]], [p1[1], p2[1]], color="#1d4ed8", s=34, zorder=4)
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#475569", lw=1.5, zorder=3)
        for lam in [0.22, 0.42, 0.60, 0.80]:
            ax.scatter([p1[0] + lam * (p2[0] - p1[0])],
                       [p1[1] + lam * (p2[1] - p1[1])],
                       color="#f59e0b", s=22, zorder=5)
        ax.text(5.0, 5.55, "Single 1D path (1:1 parity)", ha="center", va="center",
                fontsize=7.3, color="#b45309", fontweight="bold")

    elif kind == "preserving":
        # Tightly regularized core cluster, ignores transverse/angular spread
        rng = np.random.default_rng(19)
        ax.scatter(7.8 + rng.normal(0, 0.65, 12), 3.3 + rng.normal(0, 0.48, 12),
                   color="#ef4444", alpha=0.45, s=14)
        cx, cy = 3.0, 2.3
        circle = plt.Circle((cx, cy), 1.35, color="#dbeafe", ec="#3b82f6", lw=1.1, ls="--")
        ax.add_patch(circle)
        pts_x = [2.2, 3.6, 2.8, 3.3, 2.5]
        pts_y = [1.9, 2.7, 2.9, 1.8, 2.4]
        ax.scatter(pts_x, pts_y, color="#1d4ed8", s=28, zorder=4)
        ax.scatter([2.9, 3.1], [2.2, 2.5], color="#10b981", s=24, zorder=5)
        ax.text(5.0, 5.55, "Convex hull confinement", ha="center", va="center",
                fontsize=7.3, color="#0369a1", fontweight="bold")

    elif kind == "distance":
        # Distance rings without unified angular/orthogonal switching
        rng = np.random.default_rng(23)
        ax.scatter(7.8 + rng.normal(0, 0.65, 12), 3.3 + rng.normal(0, 0.48, 12),
                   color="#ef4444", alpha=0.45, s=14)
        ax.scatter([2.8], [2.2], color="#1d4ed8", s=34, zorder=4)
        for r in [0.9, 1.65]:
            ring = plt.Circle((2.8, 2.2), r, fill=False, ec="#6366f1", lw=1.0, ls=":")
            ax.add_patch(ring)
        ax.scatter([3.7, 2.1, 3.4], [2.9, 1.6, 1.3], color="#8b5cf6", s=24, zorder=5)
        ax.text(5.0, 5.55, "Isotropic distance only", ha="center", va="center",
                fontsize=7.3, color="#4338ca", fontweight="bold")


def build_figure():
    fig = plt.figure(figsize=(11.6, 6.2), dpi=300, facecolor="#ffffff")
    main_ax = fig.add_axes([0, 0, 1, 1])
    main_ax.set_xlim(0, 1)
    main_ax.set_ylim(0, 1)
    main_ax.axis("off")

    # Title bar
    main_ax.text(
        0.5, 0.962,
        "Evolution of Synthetic Oversampling Paradigms & Research Gaps Addressed by CASPER",
        ha="center", va="center", fontsize=13.0, fontweight="bold", color="#0f172a"
    )
    main_ax.text(
        0.5, 0.924,
        "Mapping Sections 1.1.1–1.1.4 Literature Limitations to the Proposed Geometry-Guided Latent Framework (Section 1.1.5)",
        ha="center", va="center", fontsize=9.2, color="#475569"
    )

    cards = [
        {
            "sec": "1.1.1  Input-Space",
            "title": "Conventional Oversampling",
            "refs": "SMOTE, Borderline, ADASYN [3–8]",
            "mech": "• Interpolates directly in\n  pixel / raw feature space",
            "gap": "Gap: Ignores non-linear image\nmanifolds; boundary crossing",
            "hdr_bg": "#fee2e2", "hdr_fg": "#991b1b", "edge": "#fca5a5", "bg": "#fffafb",
            "icon": "input"
        },
        {
            "sec": "1.1.2  Deep Latent",
            "title": "Latent-Space Interpolation",
            "refs": "DeepSMOTE, CapsGAN, AE [9–13]",
            "mech": "• Extracts embeddings before\n  applying linear interpolation",
            "gap": "Gap: Single chord trajectory;\nuncontrolled 1:1 parity bloat",
            "hdr_bg": "#fef3c7", "hdr_fg": "#92400e", "edge": "#fcd34d", "bg": "#fffdf7",
            "icon": "latent"
        },
        {
            "sec": "1.1.3  Class-Preserving",
            "title": "Distribution-Aware Latent",
            "refs": "Faithful RAE, GD/CS-SMOTE [14–17]",
            "mech": "• Regularizes latent space for\n  class consistency & core seeds",
            "gap": "Gap: Omits angular/orthogonal\ndirections & saturation stop",
            "hdr_bg": "#e0f2fe", "hdr_fg": "#075985", "edge": "#7dd3fc", "bg": "#f8fcff",
            "icon": "preserving"
        },
        {
            "sec": "1.1.4  Distance-Guided",
            "title": "Probabilistic Geometry",
            "refs": "DPDA [18], Latent Audit [19]",
            "mech": "• Models distance distributions\n  with KL / statistical filtering",
            "gap": "Gap: No regime-adaptive\nstrategy or clearance gate",
            "hdr_bg": "#ede9fe", "hdr_fg": "#4c1d95", "edge": "#c4b5fd", "bg": "#faf8ff",
            "icon": "distance"
        }
    ]

    # Geometry of the 4 top cards
    left_margin = 0.025
    gap_w = 0.022
    card_w = (1.0 - 2 * left_margin - 3 * gap_w) / 4.0
    card_y = 0.365
    card_h = 0.515

    for idx, c in enumerate(cards):
        x0 = left_margin + idx * (card_w + gap_w)

        # Outer card
        box = FancyBboxPatch(
            (x0, card_y), card_w, card_h,
            boxstyle="round,pad=0.0,rounding_size=0.015",
            fc=c["bg"], ec=c["edge"], lw=1.4, zorder=1
        )
        main_ax.add_patch(box)

        # Card header strip
        hdr_h = 0.088
        hdr = FancyBboxPatch(
            (x0, card_y + card_h - hdr_h), card_w, hdr_h,
            boxstyle="round,pad=0.0,rounding_size=0.015",
            fc=c["hdr_bg"], ec=c["edge"], lw=1.2, zorder=2
        )
        main_ax.add_patch(hdr)
        main_ax.text(x0 + card_w / 2, card_y + card_h - 0.028, c["sec"],
                     ha="center", va="center", fontsize=8.8, fontweight="bold", color=c["hdr_fg"], zorder=3)
        main_ax.text(x0 + card_w / 2, card_y + card_h - 0.062, c["title"],
                     ha="center", va="center", fontsize=9.2, fontweight="bold", color="#0f172a", zorder=3)

        # Refs line
        main_ax.text(x0 + card_w / 2, card_y + card_h - 0.112, c["refs"],
                     ha="center", va="center", fontsize=7.6, style="italic", color="#334155", zorder=3)

        # Mini icon inset
        icon_rect = [x0 + 0.014, card_y + 0.210, card_w - 0.028, 0.165]
        draw_mini_icon(fig, icon_rect, c["icon"])

        # Mechanism bullet
        main_ax.text(x0 + 0.012, card_y + 0.158, c["mech"],
                     ha="left", va="center", fontsize=8.1, color="#1e293b", linespacing=1.28, zorder=3)

        # Bottom Gap badge inside card
        gap_box = FancyBboxPatch(
            (x0 + 0.010, card_y + 0.014), card_w - 0.020, 0.090,
            boxstyle="round,pad=0.0,rounding_size=0.010",
            fc="#ffffff", ec=c["edge"], lw=1.0, zorder=2
        )
        main_ax.add_patch(gap_box)
        main_ax.text(x0 + card_w / 2, card_y + 0.059, c["gap"],
                     ha="center", va="center", fontsize=7.8, fontweight="bold",
                     color=c["hdr_fg"], linespacing=1.25, zorder=3)

        # Evolution arrow between cards
        if idx < 3:
            ax_start = x0 + card_w + 0.002
            ax_end = x0 + card_w + gap_w - 0.002
            arr = FancyArrowPatch(
                (ax_start, card_y + card_h - 0.044),
                (ax_end, card_y + card_h - 0.044),
                arrowstyle="-|>", mutation_scale=13, lw=1.6, color="#64748b", zorder=4
            )
            main_ax.add_patch(arr)

        # Downward connector from each card gap to CASPER synthesis bar
        cx = x0 + card_w / 2
        d_arr = FancyArrowPatch(
            (cx, card_y - 0.004), (cx, 0.292),
            arrowstyle="-|>", mutation_scale=12, lw=1.4, color="#0f766e", zorder=4
        )
        main_ax.add_patch(d_arr)

    # Bottom Synthesis Bar: 1.1.5 CASPER (Ours)
    bot_y, bot_h = 0.030, 0.256
    bot_w = 1.0 - 2 * left_margin
    bot_box = FancyBboxPatch(
        (left_margin, bot_y), bot_w, bot_h,
        boxstyle="round,pad=0.0,rounding_size=0.016",
        fc="#f0fdfa", ec="#0d9488", lw=1.8, zorder=1
    )
    main_ax.add_patch(bot_box)

    bot_hdr_h = 0.058
    bot_hdr = FancyBboxPatch(
        (left_margin, bot_y + bot_h - bot_hdr_h), bot_w, bot_hdr_h,
        boxstyle="round,pad=0.0,rounding_size=0.016",
        fc="#0f766e", ec="#0d9488", lw=1.2, zorder=2
    )
    main_ax.add_patch(bot_hdr)
    main_ax.text(
        0.5, bot_y + bot_h - bot_hdr_h / 2,
        "1.1.5  Proposed CASPER Framework: Addressing Identified Gaps in a Unified Latent Space",
        ha="center", va="center", fontsize=10.2, fontweight="bold", color="#ffffff", zorder=3
    )

    # Three pillars inside CASPER bar
    pillars = [
        {
            "title": "1. Four Explicit Geometric Operators",
            "body": "M1 Euclidean (chords)  |  M2 Cosine (angular rays)\nM3 Perpendicular (lateral)  |  M4 Cosine–Perp.\nMatched to dataset COI & MNA regime profiles",
            "ec": "#14b8a6"
        },
        {
            "title": "2. Dual-Gate Candidate Validation",
            "body": "Gate A (Clearance): retains $\\geq$ 92% parent margin\nGate B (Redundancy): filters duplicates ($\\tau_{\\mathrm{red}} = Q_{0.95}$)\nPrevents label encroachment & mode collapse",
            "ec": "#0284c7"
        },
        {
            "title": "3. Saturation-Aware Stopping Control",
            "body": "Level 1 — Moving acceptance ($\\overline{A} < 0.15$)\nLevel 2 — Dispersion stability ($\\Delta D < 10^{-4}$)\nAvoids 1:1 parity; reduces volume by 36%–91%",
            "ec": "#4f46e5"
        }
    ]

    p_gap = 0.015
    p_inner_margin = left_margin + 0.014
    p_w = (bot_w - 0.028 - 2 * p_gap) / 3.0
    p_y = bot_y + 0.018
    p_h = bot_h - bot_hdr_h - 0.034

    for idx, p in enumerate(pillars):
        px = p_inner_margin + idx * (p_w + p_gap)
        pbox = FancyBboxPatch(
            (px, p_y), p_w, p_h,
            boxstyle="round,pad=0.0,rounding_size=0.012",
            fc="#ffffff", ec=p["ec"], lw=1.3, zorder=2
        )
        main_ax.add_patch(pbox)
        main_ax.text(px + p_w / 2, p_y + p_h - 0.028, p["title"],
                     ha="center", va="center", fontsize=8.8, fontweight="bold", color="#0f172a", zorder=3)
        main_ax.text(px + p_w / 2, p_y + (p_h - 0.042) / 2, p["body"],
                     ha="center", va="center", fontsize=7.5, color="#334155", linespacing=1.42, zorder=3)

    out_png = os.path.join(OUT_DIR, "Figure_Related_Work_Taxonomy.png")
    out_pdf = os.path.join(OUT_DIR, "Figure_Related_Work_Taxonomy.pdf")
    out_jpg = os.path.join(OUT_DIR, "Figure_Related_Work_Taxonomy.jpeg")

    plt.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.savefig(out_pdf, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)

    from PIL import Image
    Image.open(out_png).convert("RGB").save(out_jpg, "JPEG", quality=95, dpi=(300, 300))
    print("Saved:", out_png)
    print("Saved:", out_pdf)
    print("Saved:", out_jpg)


if __name__ == "__main__":
    build_figure()
