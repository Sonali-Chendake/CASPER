"""
In-depth Analysis and Visualization for Oxford Flowers 17 Dataset
Generates detailed metrics, CSV reports, and visualization charts.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

DATASET_DIR = os.path.join(os.environ.get("CASPER_DATA_DIR", os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "datasets")), "oxford_flowers17")
CSV_PATH = os.path.join(DATASET_DIR, "metadata", "dataset_info.csv")
METADATA_DIR = os.path.join(DATASET_DIR, "metadata")
ARTIFACT_DIR = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))), "results", "figures")

def run_analysis():
    df = pd.read_csv(CSV_PATH)

    # Collect image metrics
    widths, heights, aspect_ratios, file_sizes = [], [], [], []
    r_means, g_means, b_means = [], [], []

    for _, row in df.iterrows():
        full_p = os.path.join(DATASET_DIR, row["class_filepath"])
        file_sizes.append(os.path.getsize(full_p) / 1024.0)  # KB
        with Image.open(full_p) as img:
            w, h = img.size
            widths.append(w)
            heights.append(h)
            aspect_ratios.append(w / h)
            arr = np.array(img.convert("RGB"))
            r_means.append(arr[:, :, 0].mean())
            g_means.append(arr[:, :, 1].mean())
            b_means.append(arr[:, :, 2].mean())

    df["width"] = widths
    df["height"] = heights
    df["aspect_ratio"] = aspect_ratios
    df["size_kb"] = file_sizes
    df["r_mean"] = r_means
    df["g_mean"] = g_means
    df["b_mean"] = b_means

    # Per-class summary statistics
    class_stats = []
    for class_id, group in df.groupby("class_id"):
        cname = group["class_name"].iloc[0]
        class_stats.append({
            "class_id": class_id,
            "class_name": cname,
            "total_count": len(group),
            "percentage": f"{(len(group) / len(df)) * 100:.2f}%",
            "train_split1": len(group[group["split1"] == "train"]),
            "val_split1": len(group[group["split1"] == "val"]),
            "test_split1": len(group[group["split1"] == "test"]),
            "avg_width": round(group["width"].mean(), 1),
            "avg_height": round(group["height"].mean(), 1),
            "avg_size_kb": round(group["size_kb"].mean(), 1),
            "rgb_mean": f"({group['r_mean'].mean():.1f}, {group['g_mean'].mean():.1f}, {group['b_mean'].mean():.1f})"
        })

    df_stats = pd.DataFrame(class_stats)
    stats_csv_path = os.path.join(METADATA_DIR, "class_detailed_metrics.csv")
    df_stats.to_csv(stats_csv_path, index=False)
    print(f"Detailed class metrics saved to: {stats_csv_path}")

    # Generate Analysis Visualization Figure
    generate_charts(df, df_stats)

    return df, df_stats

def generate_charts(df, df_stats):
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.25)

    # 1. Bar Chart: Image Counts per Class with Split Breakdown
    ax1 = fig.add_subplot(gs[0, 0])
    classes = [f"{row['class_id']}. {row['class_name'].capitalize()}" for _, row in df_stats.iterrows()]
    train_c = df_stats["train_split1"].values
    val_c = df_stats["val_split1"].values
    test_c = df_stats["test_split1"].values

    x = np.arange(len(classes))
    bar_w = 0.65
    ax1.barh(x, train_c, height=bar_w, label="Train (40)", color="#2563EB")
    ax1.barh(x, val_c, height=bar_w, left=train_c, label="Val (20)", color="#0D9488")
    ax1.barh(x, test_c, height=bar_w, left=train_c + val_c, label="Test (20)", color="#D97706")

    ax1.set_yticks(x)
    ax1.set_yticklabels(classes, fontsize=9)
    ax1.set_xlabel("Number of Images", fontsize=11, weight="bold")
    ax1.set_title("Image Counts & Partition per Class (100% Balanced: 80 each)", fontsize=13, weight="bold")
    ax1.set_xlim(0, 95)
    for i in range(len(classes)):
        ax1.text(82, i, "80 (100%)", va="center", fontsize=9, color="#475569", weight="bold")
    ax1.legend(loc="lower right", frameon=True)
    ax1.invert_yaxis()
    ax1.grid(axis="x", linestyle="--", alpha=0.5)

    # 2. Scatter Plot: Width vs Height Distribution
    ax2 = fig.add_subplot(gs[0, 1])
    scatter = ax2.scatter(
        df["width"],
        df["height"],
        c=df["class_id"],
        cmap="tab20",
        alpha=0.6,
        edgecolors="none",
        s=30
    )
    ax2.set_xlabel("Width (pixels)", fontsize=11, weight="bold")
    ax2.set_ylabel("Height (pixels)", fontsize=11, weight="bold")
    ax2.set_title(f"Image Resolution Distribution (Mean: {df['width'].mean():.0f} × {df['height'].mean():.0f})", fontsize=13, weight="bold")
    ax2.axvline(df["width"].mean(), color="red", linestyle="--", alpha=0.6, label=f"Mean Width: {df['width'].mean():.0f}")
    ax2.axhline(df["height"].mean(), color="blue", linestyle="--", alpha=0.6, label=f"Mean Height: {df['height'].mean():.0f}")
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right", frameon=True)

    # 3. Color Profile per Class (RGB Swatches)
    ax3 = fig.add_subplot(gs[1, 0])
    swatches = []
    class_labels = []
    for _, row in df_stats.iterrows():
        c_grp = df[df["class_id"] == row["class_id"]]
        r = c_grp["r_mean"].mean() / 255.0
        g = c_grp["g_mean"].mean() / 255.0
        b = c_grp["b_mean"].mean() / 255.0
        swatches.append([r, g, b])
        class_labels.append(row["class_name"].capitalize())

    swatch_matrix = np.array(swatches)[:, np.newaxis, :]
    ax3.imshow(swatch_matrix, aspect=0.3)
    ax3.set_yticks(np.arange(len(class_labels)))
    ax3.set_yticklabels(class_labels, fontsize=9)
    ax3.set_xticks([])
    ax3.set_title("Average Chromatic Signature (RGB Profile per Class)", fontsize=13, weight="bold")
    for i, (r, g, b) in enumerate(swatches):
        ax3.text(0, i, f"RGB: ({int(r*255)}, {int(g*255)}, {int(b*255)})",
                 ha="center", va="center", color="white" if (r*0.299 + g*0.587 + b*0.114) < 0.5 else "black",
                 fontsize=8, weight="bold")

    # 4. Box Plot: File Size (KB) Distribution across Classes
    ax4 = fig.add_subplot(gs[1, 1])
    class_sizes = [df[df["class_id"] == i]["size_kb"].values for i in range(1, 18)]
    bplot = ax4.boxplot(
        class_sizes,
        labels=[f"{i}" for i in range(1, 18)],
        patch_artist=True,
        showmeans=True
    )
    for patch in bplot["boxes"]:
        patch.set_facecolor("#E0E7FF")
        patch.set_edgecolor("#4F46E5")

    ax4.set_xlabel("Class ID (1 to 17)", fontsize=11, weight="bold")
    ax4.set_ylabel("File Size (KB)", fontsize=11, weight="bold")
    ax4.set_title(f"Image File Size Distribution (Overall Mean: {df['size_kb'].mean():.1f} KB)", fontsize=13, weight="bold")
    ax4.grid(axis="y", linestyle="--", alpha=0.5)

    plt.suptitle("Oxford Flowers 17: Comprehensive Dataset Analysis Dashboard", fontsize=16, weight="bold", y=0.98)

    out_plot = os.path.join(METADATA_DIR, "flowers17_analysis_dashboard.png")
    out_artifact = os.path.join(ARTIFACT_DIR, "flowers17_analysis_dashboard.png")

    plt.savefig(out_plot, dpi=180, bbox_inches="tight")
    plt.savefig(out_artifact, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Analysis dashboard saved to: {out_plot}")

if __name__ == "__main__":
    run_analysis()
