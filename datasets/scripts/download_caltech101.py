"""
Download and Preparation Script for Caltech-101 Dataset
Based on specifications from: https://github.com/kaist-dmlab/pcb/blob/main/DATASETS.md

Target Directory Structure:
caltech-101/
├── 101_ObjectCategories/
│   ├── accordion/
│   ├── airplanes/
│   └── ...
├── Annotations/ (bounding box & contour annotations)
├── split_zhou_Caltech101.json
└── download_caltech101.py
"""

import os
import sys
import json
import time
import zipfile
import tarfile
import shutil
import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# URLs
DATASET_URLS = [
    "https://huggingface.co/datasets/HuggingFaceM4/Caltech-101/resolve/main/caltech-101.zip",
    "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip"
]
SPLIT_GDRIVE_ID = "1hyarUivQE36mY6jSomru6Fjd-JzwcCzN"
SPLIT_GDRIVE_URL = f"https://drive.google.com/uc?id={SPLIT_GDRIVE_ID}&export=download"

_DATA_ROOT = os.environ.get("CASPER_DATA_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE_DIR = os.path.join(_DATA_ROOT, "caltech-101")
os.makedirs(BASE_DIR, exist_ok=True)
ZIP_PATH = os.path.join(BASE_DIR, "caltech-101.zip")
SPLIT_JSON_PATH = os.path.join(BASE_DIR, "split_zhou_Caltech101.json")
CATEGORIES_DIR = os.path.join(BASE_DIR, "101_ObjectCategories")
ANNOTATIONS_DIR = os.path.join(BASE_DIR, "Annotations")

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}


def download_file(urls, target_path, desc="Downloading", max_retries=3):
    if isinstance(urls, str):
        urls = [urls]

    for url in urls:
        print(f"\n[+] {desc} from: {url}")
        session = requests.Session()
        session.verify = False

        for attempt in range(1, max_retries + 1):
            try:
                response = session.get(url, headers=HEADERS, stream=True, timeout=60)
                response.raise_for_status()

                total_size = int(response.headers.get("content-length", 0))
                block_size = 1024 * 1024  # 1MB
                downloaded = 0

                with open(target_path, "wb") as f:
                    for chunk in response.iter_content(chunk_size=block_size):
                        if chunk:
                            f.write(chunk)
                            downloaded += len(chunk)
                            if total_size > 0:
                                pct = (downloaded / total_size) * 100
                                mb_curr = downloaded / (1024 * 1024)
                                mb_tot = total_size / (1024 * 1024)
                                sys.stdout.write(f"\r    Progress: {pct:6.2f}% ({mb_curr:5.1f}/{mb_tot:5.1f} MB)")
                            else:
                                mb_curr = downloaded / (1024 * 1024)
                                sys.stdout.write(f"\r    Downloaded: {mb_curr:5.1f} MB")
                            sys.stdout.flush()

                print(f"\n    Saved successfully to: {target_path}")
                return
            except Exception as e:
                print(f"\n    [!] Attempt {attempt}/{max_retries} failed on {url}: {e}")
                if os.path.exists(target_path):
                    try:
                        os.remove(target_path)
                    except Exception:
                        pass
                if attempt < max_retries:
                    time.sleep(3)

    raise RuntimeError(f"Failed to download from all provided URLs: {urls}")


def download_split_json():
    if os.path.exists(SPLIT_JSON_PATH) and os.path.getsize(SPLIT_JSON_PATH) > 100000:
        print(f"[i] Split file already exists ({os.path.getsize(SPLIT_JSON_PATH):,} bytes): {SPLIT_JSON_PATH}")
        return

    download_file(SPLIT_GDRIVE_URL, SPLIT_JSON_PATH, "Downloading split_zhou_Caltech101.json")


def download_and_extract_images():
    if os.path.exists(CATEGORIES_DIR) and len(os.listdir(CATEGORIES_DIR)) >= 101:
        print(f"[i] 101_ObjectCategories already extracted at: {CATEGORIES_DIR}")
        return

    # Download caltech-101.zip if not present or incomplete (< 130 MB)
    if not os.path.exists(ZIP_PATH) or os.path.getsize(ZIP_PATH) < 130 * 1024 * 1024:
        download_file(DATASET_URLS, ZIP_PATH, "Downloading caltech-101.zip")
    else:
        print(f"[i] caltech-101.zip already downloaded ({os.path.getsize(ZIP_PATH):,} bytes): {ZIP_PATH}")

    # Extract caltech-101.zip
    print("\n[+] Extracting caltech-101.zip...")
    temp_extract_dir = os.path.join(BASE_DIR, "_temp_zip_extract")
    os.makedirs(temp_extract_dir, exist_ok=True)

    with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
        zf.extractall(temp_extract_dir)

    search_dir = temp_extract_dir
    found_tar_categories = None
    found_tar_annotations = None

    for root, dirs, files in os.walk(search_dir):
        for f in files:
            full_p = os.path.join(root, f)
            if f == "101_ObjectCategories.tar.gz":
                found_tar_categories = full_p
            elif f == "Annotations.tar":
                found_tar_annotations = full_p

    if not found_tar_categories:
        raise FileNotFoundError("Could not find 101_ObjectCategories.tar.gz inside the zip file!")

    print(f"[+] Extracting {os.path.basename(found_tar_categories)} to {BASE_DIR}...")
    with tarfile.open(found_tar_categories, "r:*") as tar:
        tar.extractall(BASE_DIR)

    if found_tar_annotations:
        print(f"[+] Extracting {os.path.basename(found_tar_annotations)} to {BASE_DIR}...")
        with tarfile.open(found_tar_annotations, "r:*") as tar:
            tar.extractall(BASE_DIR)

    # Clean up temporary directory and zip file
    print("[+] Cleaning up temporary extraction files...")
    shutil.rmtree(temp_extract_dir, ignore_errors=True)
    if os.path.exists(ZIP_PATH):
        os.remove(ZIP_PATH)
        print("    Removed caltech-101.zip to save disk space.")


def verify_dataset():
    print("\n" + "=" * 65)
    print("           CALTECH-101 DATASET VERIFICATION")
    print("=" * 65)

    if not os.path.exists(CATEGORIES_DIR):
        print(f"[!] Error: {CATEGORIES_DIR} does not exist!")
        return

    categories = sorted([d for d in os.listdir(CATEGORIES_DIR) if os.path.isdir(os.path.join(CATEGORIES_DIR, d))])
    total_images = 0
    cat_counts = {}

    for cat in categories:
        cat_p = os.path.join(CATEGORIES_DIR, cat)
        imgs = [f for f in os.listdir(cat_p) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        cat_counts[cat] = len(imgs)
        total_images += len(imgs)

    print(f"[OK] Total category directories: {len(categories)}")
    print(f"[OK] Total images in 101_ObjectCategories: {total_images}")

    # Check split file
    if os.path.exists(SPLIT_JSON_PATH):
        with open(SPLIT_JSON_PATH, "r") as f:
            splits = json.load(f)
        train_count = len(splits.get("train", []))
        val_count = len(splits.get("val", []))
        test_count = len(splits.get("test", []))
        print(f"[OK] Benchmark Split (split_zhou_Caltech101.json):")
        print(f"    - Train samples: {train_count}")
        print(f"    - Val samples:   {val_count}")
        print(f"    - Test samples:  {test_count}")
        print(f"    - Total split samples: {train_count + val_count + test_count}")

    print(f"\n[OK] Annotations directory: {'Found' if os.path.exists(ANNOTATIONS_DIR) else 'Not Found'}")

    print("\nSample Categories & Counts:")
    for cat in categories[:8]:
        print(f"  - {cat:25}: {cat_counts[cat]} images")
    print("  ... (and 94 more classes)")
    print(f"\nDataset successfully prepared at: {BASE_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    download_split_json()
    download_and_extract_images()
    verify_dataset()
