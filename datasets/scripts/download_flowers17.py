"""
Oxford Flowers 17 Dataset Downloader, Organizer, and Verifier
Source: Visual Geometry Group, University of Oxford
URL: https://www.robots.ox.ac.uk/~vgg/data/flowers/17/
Publication: Nilsback, M-E. and Zisserman, A. CVPR 2006
"""

import os
import sys
import tarfile
import urllib3
import requests
import scipy.io
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from tqdm import tqdm

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Official Download URLs
IMAGE_ARCHIVE_URL = "https://thor.robots.ox.ac.uk/flowers/17/17flowers.tgz"
DATASPLITS_URL = "https://thor.robots.ox.ac.uk/flowers/17/datasplits.mat"
ALT_IMAGE_URL = "https://www.robots.ox.ac.uk/~vgg/data/flowers/17/17flowers.tgz"
ALT_SPLITS_URL = "https://www.robots.ox.ac.uk/~vgg/data/flowers/17/datasplits.mat"

# Official 17 flower categories in image index order (80 images each, 1-based index)
# 1-80: daffodil, 81-160: snowdrop, etc.
CLASS_NAMES = [
    "daffodil",      # 1: 0001 - 0080
    "snowdrop",      # 2: 0081 - 0160
    "lilyvalley",    # 3: 0161 - 0240
    "bluebell",      # 4: 0241 - 0320
    "crocus",        # 5: 0321 - 0400
    "iris",          # 6: 0401 - 0480
    "tigerlily",     # 7: 0481 - 0560
    "tulip",         # 8: 0561 - 0640
    "fritillary",    # 9: 0641 - 0720
    "sunflower",     # 10: 0721 - 0800
    "daisy",         # 11: 0801 - 0880
    "coltsfoot",     # 12: 0881 - 0960
    "dandelion",     # 13: 0961 - 1040
    "cowslip",       # 14: 1041 - 1120
    "buttercup",     # 15: 1121 - 1200
    "windflower",    # 16: 1201 - 1280
    "pansy"          # 17: 1281 - 1360
]

_DATA_ROOT = os.environ.get("CASPER_DATA_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CURRENT_DIR = os.path.join(_DATA_ROOT, "oxford_flowers17")
os.makedirs(CURRENT_DIR, exist_ok=True)
ARCHIVE_PATH = os.path.join(CURRENT_DIR, "17flowers.tgz")
SPLITS_PATH = os.path.join(CURRENT_DIR, "datasplits.mat")
RAW_JPG_DIR = os.path.join(CURRENT_DIR, "jpg")
ORGANIZED_DIR = os.path.join(CURRENT_DIR, "images_by_class")
METADATA_DIR = os.path.join(CURRENT_DIR, "metadata")

def download_file(url, alt_url, dest_path, desc):
    """Download a file with progress bar and fallback URL."""
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        print(f"File already exists: {dest_path} ({os.path.getsize(dest_path):,} bytes). Skipping download.")
        return dest_path

    print(f"\nDownloading {desc}...")
    headers = {"User-Agent": "Mozilla/5.0"}
    target_url = url

    try:
        r = requests.get(target_url, headers=headers, stream=True, verify=False, allow_redirects=True, timeout=30)
        r.raise_for_status()
    except Exception:
        print(f"Primary URL failed, switching to mirror {alt_url}...")
        target_url = alt_url
        r = requests.get(target_url, headers=headers, stream=True, verify=False, allow_redirects=True, timeout=30)
        r.raise_for_status()

    total_size = int(r.headers.get("content-length", 0))
    chunk_size = 1024 * 1024
    temp_path = dest_path + ".tmp"

    with open(temp_path, "wb") as f, tqdm(total=total_size, unit="B", unit_scale=True, desc=desc) as pbar:
        for chunk in r.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))

    if os.path.exists(dest_path):
        os.remove(dest_path)
    os.rename(temp_path, dest_path)
    print(f"Saved: {dest_path} ({os.path.getsize(dest_path):,} bytes)")
    return dest_path

def extract_images(archive_path):
    """Extract 17flowers.tgz."""
    if os.path.exists(RAW_JPG_DIR) and len(os.listdir(RAW_JPG_DIR)) == 1360:
        print(f"Images already extracted at: {RAW_JPG_DIR} (1,360 files).")
        return RAW_JPG_DIR

    print(f"\nExtracting images from {archive_path}...")
    with tarfile.open(archive_path, "r:gz") as tar:
        members = tar.getmembers()
        with tqdm(total=len(members), desc="Extracting Tar Members") as pbar:
            for member in members:
                tar.extract(member, path=CURRENT_DIR)
                pbar.update(1)

    print(f"Extraction complete. Total images in {RAW_JPG_DIR}: {len(os.listdir(RAW_JPG_DIR))}")
    return RAW_JPG_DIR

def organize_and_catalog(jpg_dir, splits_path):
    """Organize images into class folders and generate metadata CSVs."""
    os.makedirs(ORGANIZED_DIR, exist_ok=True)
    os.makedirs(METADATA_DIR, exist_ok=True)

    # Load datasplits.mat
    mat = scipy.io.loadmat(splits_path)
    # trn1, val1, tst1 (each 1-based image indices)
    trn1_set = set(mat["trn1"].flatten())
    val1_set = set(mat["val1"].flatten())
    tst1_set = set(mat["tst1"].flatten())

    trn2_set = set(mat["trn2"].flatten())
    val2_set = set(mat["val2"].flatten())
    tst2_set = set(mat["tst2"].flatten())

    trn3_set = set(mat["trn3"].flatten())
    val3_set = set(mat["val3"].flatten())
    tst3_set = set(mat["tst3"].flatten())

    def get_split(img_id, trn_s, val_s, tst_s):
        if img_id in trn_s:
            return "train"
        elif img_id in val_s:
            return "val"
        elif img_id in tst_s:
            return "test"
        return "unknown"

    records = []
    class_summary = []

    print("\nOrganizing images by flower class...")
    for class_idx, class_name in enumerate(CLASS_NAMES, start=1):
        folder_name = f"{class_idx:02d}_{class_name}"
        class_folder = os.path.join(ORGANIZED_DIR, folder_name)
        os.makedirs(class_folder, exist_ok=True)

        start_img_id = (class_idx - 1) * 80 + 1
        end_img_id = class_idx * 80

        class_summary.append({
            "class_id": class_idx,
            "class_name": class_name,
            "folder_name": folder_name,
            "image_count": 80,
            "start_image": f"image_{start_img_id:04d}.jpg",
            "end_image": f"image_{end_img_id:04d}.jpg"
        })

        for img_id in range(start_img_id, end_img_id + 1):
            fname = f"image_{img_id:04d}.jpg"
            src_path = os.path.join(jpg_dir, fname)
            dst_path = os.path.join(class_folder, fname)

            # Copy image to class folder if not already there
            if not os.path.exists(dst_path):
                import shutil
                shutil.copy2(src_path, dst_path)

            rel_class_path = os.path.relpath(dst_path, CURRENT_DIR).replace("\\", "/")
            rel_raw_path = os.path.relpath(src_path, CURRENT_DIR).replace("\\", "/")

            records.append({
                "image_id": img_id,
                "filename": fname,
                "class_id": class_idx,
                "class_name": class_name,
                "folder_name": folder_name,
                "split1": get_split(img_id, trn1_set, val1_set, tst1_set),
                "split2": get_split(img_id, trn2_set, val2_set, tst2_set),
                "split3": get_split(img_id, trn3_set, val3_set, tst3_set),
                "class_filepath": rel_class_path,
                "raw_filepath": rel_raw_path
            })

    # Save CSVs
    df_info = pd.DataFrame(records)
    csv_info_path = os.path.join(METADATA_DIR, "dataset_info.csv")
    df_info.to_csv(csv_info_path, index=False)
    print(f"Metadata CSV saved: {csv_info_path} ({len(df_info)} rows)")

    df_classes = pd.DataFrame(class_summary)
    csv_classes_path = os.path.join(METADATA_DIR, "class_labels.csv")
    df_classes.to_csv(csv_classes_path, index=False)
    print(f"Class summary CSV saved: {csv_classes_path} (17 classes)")

    # Verify All Images
    verify_dataset(df_info)

    # Generate Visual Grid Preview
    generate_showcase_grid(df_info)

    # Print Summary Table
    print("\n" + "=" * 70)
    print("OXFORD FLOWERS 17 DATASET SUMMARY")
    print("=" * 70)
    print(f"Dataset Location    : {CURRENT_DIR}")
    print(f"Total Categories    : {len(CLASS_NAMES)}")
    print(f"Images per Class    : 80 (Perfectly balanced)")
    print(f"Total Images        : {len(df_info)}")
    print(f"Official Splits     : 3 benchmark splits (Train: 40, Val: 20, Test: 20 per class)")
    print(f"Raw Images Dir      : {RAW_JPG_DIR}")
    print(f"Organized Classes   : {ORGANIZED_DIR}")
    print(f"Metadata Directory  : {METADATA_DIR}")
    print("=" * 70)

def verify_dataset(df_info):
    """Exhaustive verification of image files."""
    print("\nVerifying image integrity across all 1,360 files...")
    corrupted = 0
    for _, row in tqdm(df_info.iterrows(), total=len(df_info), desc="Checking Images"):
        full_p = os.path.join(CURRENT_DIR, row["class_filepath"])
        try:
            with Image.open(full_p) as im:
                im.verify()
            with Image.open(full_p) as im:
                im.load()
        except Exception as e:
            corrupted += 1
            print(f"Corrupted image at {full_p}: {e}")

    assert corrupted == 0, f"Found {corrupted} corrupted images!"
    print("[PASS] All 1,360 images verified with 0 corruption or reading errors.")

def generate_showcase_grid(df_info):
    """Generate a visual grid with 1 sample from each of the 17 flower classes."""
    fig, axes = plt.subplots(3, 6, figsize=(18, 9))
    fig.suptitle("Oxford Flowers 17: All 17 Flower Categories Showcase", fontsize=16, weight="bold")

    axes_flat = axes.flatten()

    for idx, class_name in enumerate(CLASS_NAMES):
        ax = axes_flat[idx]
        sample_row = df_info[df_info["class_name"] == class_name].iloc[0]
        img_p = os.path.join(CURRENT_DIR, sample_row["class_filepath"])

        with Image.open(img_p) as im:
            ax.imshow(im)

        ax.set_title(f"Class {idx+1}: {class_name.capitalize()}\n({sample_row['filename']})", fontsize=10, weight="bold")
        ax.axis("off")

    # Hide 18th unused subplot (3x6 = 18)
    axes_flat[17].axis("off")

    plt.tight_layout()
    grid_path = os.path.join(METADATA_DIR, "flowers17_showcase_grid.png")
    plt.savefig(grid_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Visual showcase grid saved to: {grid_path}")

def main():
    download_file(IMAGE_ARCHIVE_URL, ALT_IMAGE_URL, ARCHIVE_PATH, "17flowers.tgz (Dataset Archive)")
    download_file(DATASPLITS_URL, ALT_SPLITS_URL, SPLITS_PATH, "datasplits.mat (Data Splits)")
    jpg_dir = extract_images(ARCHIVE_PATH)
    organize_and_catalog(jpg_dir, SPLITS_PATH)

if __name__ == "__main__":
    main()
