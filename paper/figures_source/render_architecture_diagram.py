import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, PathPatch
from matplotlib.path import Path
import numpy as np

# IEEE Publication Style configuration
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.5,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8
})

def draw_compact_ieee_pipeline():
    # Compact IEEE full-width aspect ratio: 19 x 8.4 inches
    fig = plt.figure(figsize=(19, 8.4), facecolor="#ffffff", dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 190)
    ax.set_ylim(0, 84)
    ax.axis("off")

    # ==============================================================================
    # COLOR PALETTE (Restrained, High-Contrast IEEE Publication Palette)
    # ==============================================================================
    C_HEADER_BG = "#1e293b"       # Slate 800
    C_SUB_BG = "#ffffff"          # Crisp White Card Background
    
    # Stage primary colors
    C_S1 = "#1d4ed8"              # Blue 700
    C_S1_LIGHT = "#f0f7ff"        # Blue 50
    C_S2 = "#6d28d9"              # Purple 700
    C_S2_LIGHT = "#faf5ff"        # Purple 50
    C_S3 = "#047857"              # Emerald 700
    C_S3_LIGHT = "#f0fdf4"        # Emerald 50
    C_S4 = "#b45309"              # Amber 700
    C_S4_LIGHT = "#fffbeb"        # Amber 50

    # Typography colors
    T_MAIN = "#0f172a"            # Slate 900
    T_MUTED = "#334155"           # Slate 700
    T_CODE = "#1e1b4b"            # Deep Navy Code

    # ==============================================================================
    # 0. MAIN TITLE BANNER (Compact & Uncluttered)
    # ==============================================================================
    banner = FancyBboxPatch((4, 75.0), 182, 6.2, boxstyle="round,pad=0.2,rounding_size=0.6",
                            facecolor=C_HEADER_BG, edgecolor="#0f172a", linewidth=1.0, zorder=2)
    ax.add_patch(banner)
    
    ax.text(95, 78.8, "AUTONOMOUS MANIFOLD-GUIDED OVERSAMPLING & ADAPTIVE STOPPING PIPELINE",
            ha="center", va="center", color="#ffffff", fontsize=11.5, fontweight="bold", zorder=3)
    ax.text(95, 76.4, 
            "Closed-Loop Latent Traversal  •  Dual Geometric Filtering  •  Saturation-Aware Kinetic Controller  •  Dual Physical Decoding",
            ha="center", va="center", color="#cbd5e1", fontsize=8.0, zorder=3)

    # Coordinates for the 4 primary horizontal stages
    y_top = 72.5
    y_bot = 7.5
    h_stage = y_top - y_bot  # 65.0

    # ==============================================================================
    # STAGE 1: INGESTION & LATENT ENCODING (x: 4 -> 43, width: 39)
    # ==============================================================================
    s1_rect = FancyBboxPatch((4, y_bot), 39, h_stage, boxstyle="round,pad=0.2,rounding_size=0.8",
                             facecolor=C_S1_LIGHT, edgecolor=C_S1, linewidth=1.2, zorder=2)
    ax.add_patch(s1_rect)

    # Header Badge
    h1 = FancyBboxPatch((5.5, y_top - 5.5), 36, 4.5, boxstyle="round,pad=0.1,rounding_size=0.4",
                        facecolor="#dbeafe", edgecolor=C_S1, linewidth=0.8, zorder=3)
    ax.add_patch(h1)
    ax.text(23.5, y_top - 3.25, "STAGE I: Ingestion & Latent Encoding", ha="center", va="center",
            color=C_S1, fontsize=9.2, fontweight="bold", zorder=4)

    # Sub-block 1.1: Imbalanced Data Input
    b1_1 = FancyBboxPatch((5.5, 42.5), 36, 22.5, boxstyle="round,pad=0.2,rounding_size=0.5",
                          facecolor=C_SUB_BG, edgecolor="#94a3b8", linewidth=0.8, zorder=3)
    ax.add_patch(b1_1)
    ax.text(7.2, 63.2, "Imbalanced Visual Datasets (X)", va="top", fontsize=8.2, fontweight="bold", color=T_MAIN, zorder=4)
    ax.text(7.2, 59.8, "• CarDD (IR = 6.7:1, Real Defect Crops)\n• MNIST & Fashion-MNIST (100:1 Step-Imbalance)\n• Starved Tail: N_maj = 4,000 vs. N_min = 40",
            va="top", fontsize=7.2, color=T_MUTED, linespacing=1.35, zorder=4)

    # Miniature distribution bar representation
    bx = 7.2
    by = 44.5
    b_heights = [6.5, 5.0, 3.6, 2.6, 1.9, 1.4, 1.0, 0.7, 0.5, 0.4]
    for i, bh in enumerate(b_heights):
        c = "#2563eb" if i == 0 else ("#ef4444" if i >= 6 else "#93c5fd")
        rect = FancyBboxPatch((bx + i * 3.25, by), 2.3, bh, boxstyle="round,pad=0.0,rounding_size=0.2",
                              facecolor=c, edgecolor="#475569", lw=0.4, zorder=4)
        ax.add_patch(rect)
    ax.text(8.3, 43.3, "Class 0", fontsize=6.2, color="#1e40af", zorder=4)
    ax.text(37.5, 43.3, "Class 9", fontsize=6.2, color="#991b1b", zorder=4)

    # Sub-block 1.2: Convolutional Encoder & Latent Space
    b1_2 = FancyBboxPatch((5.5, 9.5), 36, 31.0, boxstyle="round,pad=0.2,rounding_size=0.5",
                          facecolor=C_SUB_BG, edgecolor="#94a3b8", linewidth=0.8, zorder=3)
    ax.add_patch(b1_2)
    ax.text(7.2, 38.8, "Feature Encoder & Latent Topology", va="top", fontsize=8.2, fontweight="bold", color=T_MAIN, zorder=4)
    ax.text(7.2, 35.8, "E_ϕ: X -> Z  (Latent Bottleneck d = 512)", va="top", fontsize=7.5, fontweight="bold", color=C_S1, zorder=4)
    ax.text(7.2, 32.8, "• Frozen Parametric Encoder E_ϕ\n• Minority Seed Partition: S_c = {z_k | y_k = c}\n• Local Graph: k-NN Neighborhood N_k(x_i) (k = 5)",
            va="top", fontsize=7.2, color=T_MUTED, linespacing=1.35, zorder=4)

    # Latent scatter sketch
    sc_box = FancyBboxPatch((7.2, 11.0), 32.6, 12.0, boxstyle="round,pad=0.1,rounding_size=0.3",
                            facecolor="#f1f5f9", edgecolor="#cbd5e1", lw=0.6, zorder=4)
    ax.add_patch(sc_box)
    pts = [(11, 16.5), (16, 19.5), (20, 14.5), (25, 19.5), (30, 15.5), (35, 18.5)]
    for px, py in pts:
        ax.plot(px, py, "o", color="#dc2626", markersize=3.8, zorder=5)
    ax.plot([16, 20], [19.5, 14.5], "--", color="#94a3b8", lw=0.9, zorder=5)
    ax.plot([20, 25], [14.5, 19.5], "-", color="#b91c1c", lw=1.2, zorder=5)
    ax.text(19, 13.0, "x_i", fontsize=7.2, fontweight="bold", color="#991b1b", zorder=6)
    ax.text(26, 20.2, "x_j", fontsize=7.2, fontweight="bold", color="#991b1b", zorder=6)
    ax.text(23.5, 11.6, "Intra-class chord: v_diff = x_j - x_i", ha="center", fontsize=6.8, color="#475569", zorder=6)

    # ==============================================================================
    # STAGE 2: QUAD-DIRECTIONAL GENERATIVE CORES (x: 47 -> 90, width: 43)
    # ==============================================================================
    s2_rect = FancyBboxPatch((47, y_bot), 43, h_stage, boxstyle="round,pad=0.2,rounding_size=0.8",
                             facecolor=C_S2_LIGHT, edgecolor=C_S2, linewidth=1.2, zorder=2)
    ax.add_patch(s2_rect)

    # Header Badge
    h2 = FancyBboxPatch((48.5, y_top - 5.5), 40, 4.5, boxstyle="round,pad=0.1,rounding_size=0.4",
                        facecolor="#f3e8ff", edgecolor=C_S2, linewidth=0.8, zorder=3)
    ax.add_patch(h2)
    ax.text(68.5, y_top - 3.25, "STAGE II: 4 Directional Generative Cores", ha="center", va="center",
            color=C_S2, fontsize=9.2, fontweight="bold", zorder=4)

    # Subtitle pill
    ax.text(68.5, 64.0, "Mini-batch Generation (B = 20) in Latent Space Z", ha="center", fontsize=7.4,
            fontweight="bold", color=C_S2, zorder=4)

    # Core 1
    c1 = FancyBboxPatch((48.5, 50.0), 40, 12.0, boxstyle="round,pad=0.2,rounding_size=0.4",
                        facecolor=C_SUB_BG, edgecolor="#c084fc", linewidth=0.8, zorder=3)
    ax.add_patch(c1)
    ax.text(50.0, 60.5, "Core 1: Euclidean Chord Interpolation", va="top", fontsize=7.8, fontweight="bold", color=T_MAIN, zorder=4)
    ax.text(50.0, 57.5, "Linear convex chord between seeds x_i and x_j:", va="top", fontsize=7.0, color=T_MUTED, zorder=4)
    ax.text(68.5, 53.0, "z = x_i + λ · (x_j - x_i),    λ ~ U(0, 1)", ha="center", va="top", fontsize=7.5,
            family="monospace", color=T_CODE, zorder=4)

    # Core 2
    c2 = FancyBboxPatch((48.5, 36.5), 40, 12.0, boxstyle="round,pad=0.2,rounding_size=0.4",
                        facecolor=C_SUB_BG, edgecolor="#c084fc", linewidth=0.8, zorder=3)
    ax.add_patch(c2)
    ax.text(50.0, 47.0, "Core 2: Cosine Angular Geodesic", va="top", fontsize=7.8, fontweight="bold", color=T_MAIN, zorder=4)
    ax.text(50.0, 44.0, "Spherical manifold arc traversal preserving norm:", va="top", fontsize=7.0, color=T_MUTED, zorder=4)
    ax.text(68.5, 39.5, "z = cos(θ) · x_i + sin(θ) · u,    u ⊥ x_i", ha="center", va="top", fontsize=7.5,
            family="monospace", color=T_CODE, zorder=4)

    # Core 3
    c3 = FancyBboxPatch((48.5, 23.0), 40, 12.0, boxstyle="round,pad=0.2,rounding_size=0.4",
                        facecolor=C_SUB_BG, edgecolor="#c084fc", linewidth=0.8, zorder=3)
    ax.add_patch(c3)
    ax.text(50.0, 33.5, "Core 3: Orthogonal Volume Expansion", va="top", fontsize=7.8, fontweight="bold", color=T_MAIN, zorder=4)
    ax.text(50.0, 30.5, "Gram-Schmidt perturbation escaping 1D wireframes:", va="top", fontsize=7.0, color=T_MUTED, zorder=4)
    ax.text(68.5, 26.0, "z = z_chord + α · ||v_diff|| · v_⊥,    v_⊥ ⊥ v_diff", ha="center", va="top", fontsize=7.3,
            family="monospace", color=T_CODE, zorder=4)

    # Core 4
    c4 = FancyBboxPatch((48.5, 9.5), 40, 12.0, boxstyle="round,pad=0.2,rounding_size=0.4",
                        facecolor=C_SUB_BG, edgecolor="#c084fc", linewidth=0.8, zorder=3)
    ax.add_patch(c4)
    ax.text(50.0, 20.0, "Core 4: Blended Curvature-Orthogonal", va="top", fontsize=7.8, fontweight="bold", color=T_MAIN, zorder=4)
    ax.text(50.0, 17.0, "Simultaneous geodesic traversal & volume expansion:", va="top", fontsize=7.0, color=T_MUTED, zorder=4)
    ax.text(68.5, 12.5, "z = z_arc(θ) + α · ||v_diff|| · v_⊥", ha="center", va="top", fontsize=7.3,
            family="monospace", color=T_CODE, zorder=4)

    # ==============================================================================
    # STAGE 3: 3-TIER ADAPTIVE STOPPING & VALIDATION (x: 94 -> 140, width: 46)
    # ==============================================================================
    s3_rect = FancyBboxPatch((94, y_bot), 46, h_stage, boxstyle="round,pad=0.2,rounding_size=0.8",
                             facecolor=C_S3_LIGHT, edgecolor=C_S3, linewidth=1.2, zorder=2)
    ax.add_patch(s3_rect)

    # Header Badge
    h3 = FancyBboxPatch((95.5, y_top - 5.5), 43, 4.5, boxstyle="round,pad=0.1,rounding_size=0.4",
                        facecolor="#dcfce7", edgecolor=C_S3, linewidth=0.8, zorder=3)
    ax.add_patch(h3)
    ax.text(117.0, y_top - 3.25, "STAGE III: Kinetic Stopping Governor", ha="center", va="center",
            color=C_S3, fontsize=9.2, fontweight="bold", zorder=4)

    # Sub-block 3.1: Tier 1 Dual Validity Gates
    b3_1 = FancyBboxPatch((95.5, 37.5), 43, 27.5, boxstyle="round,pad=0.2,rounding_size=0.5",
                          facecolor=C_SUB_BG, edgecolor="#86efac", linewidth=0.8, zorder=3)
    ax.add_patch(b3_1)
    ax.text(97.2, 63.5, "Tier 1: Pre-Admission Validity Gates", va="top", fontsize=8.2, fontweight="bold", color=T_MAIN, zorder=4)

    # Gate A box
    ga = FancyBboxPatch((97.2, 50.5), 39.6, 10.0, boxstyle="round,pad=0.1,rounding_size=0.3",
                        facecolor="#f0fdf4", edgecolor="#10b981", lw=0.6, zorder=4)
    ax.add_patch(ga)
    ax.text(98.5, 59.2, "Gate A: Boundary Margin Invariance", va="top", fontsize=7.5, fontweight="bold", color="#065f46", zorder=5)
    ax.text(98.5, 56.2, "M(z_cand) ≥ β · min( M(x_i), M(x_j) ),   β = 0.92", va="top", fontsize=7.0, family="monospace", color="#064e3b", zorder=5)
    ax.text(98.5, 53.2, "• Prevents foreign boundary crossing (0.00% SVM error)", va="top", fontsize=6.8, color="#047857", zorder=5)

    # Gate B box
    gb = FancyBboxPatch((97.2, 39.0), 39.6, 10.0, boxstyle="round,pad=0.1,rounding_size=0.3",
                        facecolor="#f0fdf4", edgecolor="#10b981", lw=0.6, zorder=4)
    ax.add_patch(gb)
    ax.text(98.5, 47.7, "Gate B: Anti-Redundancy & Diversity", va="top", fontsize=7.5, fontweight="bold", color="#065f46", zorder=5)
    ax.text(98.5, 44.7, "R(z_cand) < τ_red,   τ_red = Q_95(cos-sim(S_c))", va="top", fontsize=7.0, family="monospace", color="#064e3b", zorder=5)
    ax.text(98.5, 41.7, "• Eliminates memorization and mode collapse", va="top", fontsize=6.8, color="#047857", zorder=5)

    # Sub-block 3.2: Tier 2 & Tier 3 Stopping Engine
    b3_2 = FancyBboxPatch((95.5, 9.5), 43, 26.5, boxstyle="round,pad=0.2,rounding_size=0.5",
                          facecolor=C_SUB_BG, edgecolor="#86efac", linewidth=0.8, zorder=3)
    ax.add_patch(b3_2)
    ax.text(97.2, 34.5, "Tier 2 & 3: Saturation-Aware Stopping", va="top", fontsize=8.2, fontweight="bold", color=T_MAIN, zorder=4)
    ax.text(97.2, 31.5, "• Rolling Yield Decay: A_bar(t) = (1/W) Σ [ N_acc^(t) / B ]", va="top", fontsize=7.0, color=T_MUTED, zorder=4)

    # Saturation trigger pill
    trig_box = FancyBboxPatch((97.2, 21.0), 39.6, 8.2, boxstyle="round,pad=0.1,rounding_size=0.3",
                              facecolor="#fef2f2", edgecolor="#f87171", lw=0.7, zorder=4)
    ax.add_patch(trig_box)
    ax.text(117.0, 27.5, "Autonomous Saturation Knee Condition:", ha="center", va="top", fontsize=7.2, fontweight="bold", color="#991b1b", zorder=5)
    ax.text(117.0, 24.2, "A_bar(t) < α_min  (α_min = 15%, W = 3 batches) -> HALT", ha="center", va="top", fontsize=7.2,
            fontweight="bold", family="monospace", color="#b91c1c", zorder=5)

    # Tier 3 Safety constraints
    ax.text(97.2, 18.5, "• Dynamic Attempt Budget: T_max(c) = min(10 · N_real, 10,000)", va="top", fontsize=6.8, color="#334155", zorder=4)
    ax.text(97.2, 15.5, "• Natural Parity Ceiling: N_c ≤ N_maj  (Eliminates over-generation)", va="top", fontsize=6.8, color="#334155", zorder=4)
    ax.text(97.2, 12.5, "• Dispersion Stability: |ΔD(t)| < 10^-4", va="top", fontsize=6.8, color="#334155", zorder=4)

    # ==============================================================================
    # STAGE 4: PHYSICAL DECODING & BENCHMARKING (x: 144 -> 186, width: 42)
    # ==============================================================================
    s4_rect = FancyBboxPatch((144, y_bot), 42, h_stage, boxstyle="round,pad=0.2,rounding_size=0.8",
                             facecolor=C_S4_LIGHT, edgecolor=C_S4, linewidth=1.2, zorder=2)
    ax.add_patch(s4_rect)

    # Header Badge
    h4 = FancyBboxPatch((145.5, y_top - 5.5), 39, 4.5, boxstyle="round,pad=0.1,rounding_size=0.4",
                        facecolor="#fef3c7", edgecolor=C_S4, linewidth=0.8, zorder=3)
    ax.add_patch(h4)
    ax.text(165.0, y_top - 3.25, "STAGE IV: Decoding & Benchmark", ha="center", va="center",
            color=C_S4, fontsize=9.2, fontweight="bold", zorder=4)

    # Sub-block 4.1: Domain-Specific Physical Image Decoding
    b4_1 = FancyBboxPatch((145.5, 38.5), 39, 26.5, boxstyle="round,pad=0.2,rounding_size=0.5",
                          facecolor=C_SUB_BG, edgecolor="#fde68a", linewidth=0.8, zorder=3)
    ax.add_patch(b4_1)
    ax.text(147.2, 63.5, "Domain-Specific Image Decoding", va="top", fontsize=8.2, fontweight="bold", color=T_MAIN, zorder=4)

    # Decoder A
    da = FancyBboxPatch((147.2, 51.5), 35.6, 9.2, boxstyle="round,pad=0.1,rounding_size=0.3",
                        facecolor="#fffbeb", edgecolor="#f59e0b", lw=0.6, zorder=4)
    ax.add_patch(da)
    ax.text(148.5, 59.2, "Path A: Transpose Conv Decoder (D_θ)", va="top", fontsize=7.4, fontweight="bold", color="#78350f", zorder=5)
    ax.text(148.5, 55.5, "x_tilde = D_θ(z*)  •  MNIST & Fashion-MNIST PNG cache", va="top", fontsize=6.8, color="#92400e", zorder=5)

    # Decoder B
    db = FancyBboxPatch((147.2, 40.2), 35.6, 10.0, boxstyle="round,pad=0.1,rounding_size=0.3",
                        facecolor="#fffbeb", edgecolor="#f59e0b", lw=0.6, zorder=4)
    ax.add_patch(db)
    ax.text(148.5, 48.7, "Path B: Optical Flow & Laplacian Blending", va="top", fontsize=7.4, fontweight="bold", color="#78350f", zorder=5)
    ax.text(148.5, 45.5, "Farnebäck vector flow + Laplacian pyramid blending", va="top", fontsize=6.8, color="#92400e", zorder=5)
    ax.text(148.5, 42.5, "• Retains sharp camera-native CarDD defect textures", va="top", fontsize=6.8, color="#92400e", zorder=5)

    # Sub-block 4.2: Downstream Classifier Benchmark
    b4_2 = FancyBboxPatch((145.5, 9.5), 39, 27.5, boxstyle="round,pad=0.2,rounding_size=0.5",
                          facecolor=C_SUB_BG, edgecolor="#fde68a", linewidth=0.8, zorder=3)
    ax.add_patch(b4_2)
    ax.text(147.2, 35.5, "Downstream Benchmark Triad", va="top", fontsize=8.2, fontweight="bold", color=T_MAIN, zorder=4)
    ax.text(147.2, 32.5, "• 100% Image-Level CNN & ResNet-18", va="top", fontsize=7.2, color=T_MUTED, zorder=4)
    ax.text(147.2, 29.5, "• Untouched 10,000-sample balanced test set", va="top", fontsize=7.2, color=T_MUTED, zorder=4)

    # Result Metrics Card
    m_box = FancyBboxPatch((147.2, 11.5), 35.6, 15.5, boxstyle="round,pad=0.1,rounding_size=0.3",
                           facecolor="#0f172a", edgecolor="#334155", lw=0.8, zorder=4)
    ax.add_patch(m_box)
    ax.text(165.0, 24.5, "Evaluation Triad: ACSA  •  GM  •  F1", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#38bdf8", zorder=5)
    ax.text(165.0, 19.5, "• ~10x Synthetic Volume Reduction vs. DeepSMOTE", ha="center", va="top", fontsize=7.0, color="#cbd5e1", zorder=5)
    ax.text(165.0, 15.2, "• >3.3x Downstream Training Speedup (Zero Clutter)", ha="center", va="top", fontsize=7.0, color="#fef08a", zorder=5)

    # ==============================================================================
    # SEQUENTIAL CONNECTIONS (Clean IEEE Flow Arrows)
    # ==============================================================================
    # Arrow 1: Stage 1 -> Stage 2
    a1 = FancyArrowPatch((43, 40), (47, 40), arrowstyle="-|>",
                         mutation_scale=14, color=C_S1, lw=2.0, zorder=5)
    ax.add_patch(a1)
    ax.text(45, 42.5, "S_c", ha="center", fontsize=7.8, fontweight="bold", color=C_S1,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#ffffff", edgecolor="#93c5fd", lw=0.6), zorder=6)

    # Arrow 2: Stage 2 -> Stage 3
    a2 = FancyArrowPatch((90, 40), (94, 40), arrowstyle="-|>",
                         mutation_scale=14, color=C_S2, lw=2.0, zorder=5)
    ax.add_patch(a2)
    ax.text(92, 42.5, "z_cand", ha="center", fontsize=7.5, fontweight="bold", color=C_S2,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#ffffff", edgecolor="#d8b4fe", lw=0.6), zorder=6)

    # Arrow 3: Stage 3 -> Stage 4
    a3 = FancyArrowPatch((140, 40), (144, 40), arrowstyle="-|>",
                         mutation_scale=14, color=C_S3, lw=2.0, zorder=5)
    ax.add_patch(a3)
    ax.text(142, 42.5, "z*", ha="center", fontsize=7.8, fontweight="bold", color=C_S3,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#ffffff", edgecolor="#86efac", lw=0.6), zorder=6)

    # Dynamic Feedback Loop: Stage 3 -> Stage 2
    # Active while A_bar(t) >= 15% and t < T_max
    loop_p = Path([
        (117, y_bot),        # Middle bottom of Stage 3
        (117, 3.2),          # Drop below
        (68.5, 3.2),         # Traverse to Stage 2 bottom
        (68.5, y_bot)        # Return to Stage 2
    ], [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO])
    loop_patch = PathPatch(loop_p, facecolor="none", edgecolor=C_S3, lw=1.6, linestyle="--", zorder=5)
    ax.add_patch(loop_patch)

    loop_arrow = FancyArrowPatch((68.5, 4.6), (68.5, y_bot), arrowstyle="-|>",
                                 mutation_scale=12, color=C_S3, lw=1.6, zorder=6)
    ax.add_patch(loop_arrow)

    ax.text(92.75, 3.2, "ACTIVE GENERATION LOOP (If Rolling Yield A_bar(t) >= 15% and t < T_max)",
            ha="center", va="center", fontsize=7.4, fontweight="bold", color="#065f46",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#dcfce7", edgecolor="#86efac", lw=0.8), zorder=6)

    # ==============================================================================
    # EXPORT SEPARATE IEEE COMPACT ARCHITECTURE (PNG, PDF, SVG)
    # ==============================================================================
    out_dir = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "results", "Plots", "Architecture_Diagram")
    os.makedirs(out_dir, exist_ok=True)
    
    png_path = os.path.join(out_dir, "ieee_compact_pipeline_architecture.png")
    pdf_path = os.path.join(out_dir, "ieee_compact_pipeline_architecture.pdf")
    svg_path = os.path.join(out_dir, "ieee_compact_pipeline_architecture.svg")

    plt.savefig(png_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.savefig(pdf_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.savefig(svg_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()

    print("Successfully generated separate publication-ready IEEE architecture files:")
    print(f"  • PNG: {png_path}")
    print(f"  • PDF: {pdf_path}")
    print(f"  • SVG: {svg_path}")

if __name__ == "__main__":
    draw_compact_ieee_pipeline()
