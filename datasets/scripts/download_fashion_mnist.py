"""
Download, extraction, and verification script for the official Fashion-MNIST dataset.
Source repository: https://github.com/zalandoresearch/fashion-mnist

Files:
  - train-images-idx3-ubyte.gz
  - train-labels-idx1-ubyte.gz
  - t10k-images-idx3-ubyte.gz
  - t10k-labels-idx1-ubyte.gz
"""

import os
import sys
import gzip
import struct
import csv
from collections import Counter
import requests
import urllib3

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

_DATA_ROOT = os.environ.get("CASPER_DATA_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BASE_DIR = os.path.join(_DATA_ROOT, "fashion_mnist")
os.makedirs(BASE_DIR, exist_ok=True)

MIRRORS = [
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
]

FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz"
]

CLASS_NAMES = {
    0: "T-shirt/top",
    1: "Trouser",
    2: "Pullover",
    3: "Dress",
    4: "Coat",
    5: "Sandal",
    6: "Shirt",
    7: "Sneaker",
    8: "Bag",
    9: "Ankle boot"
}

HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
}


def download_file(filename, target_path):
    if os.path.exists(target_path) and os.path.getsize(target_path) > 1000:
        print(f"[i] File already exists ({os.path.getsize(target_path):,} bytes): {filename}")
        return

    print(f"\n[+] Downloading {filename}...")
    for mirror in MIRRORS:
        url = mirror + filename
        try:
            session = requests.Session()
            session.verify = False
            response = session.get(url, headers=HEADERS, stream=True, timeout=60)
            response.raise_for_status()

            total_size = int(response.headers.get("content-length", 0))
            downloaded = 0
            block_size = 128 * 1024

            with open(target_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=block_size):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size > 0:
                            pct = (downloaded / total_size) * 100
                            mb_curr = downloaded / (1024 * 1024)
                            mb_tot = total_size / (1024 * 1024)
                            sys.stdout.write(f"\r    Progress: {pct:6.2f}% ({mb_curr:5.2f}/{mb_tot:5.2f} MB)")
                        else:
                            mb_curr = downloaded / (1024 * 1024)
                            sys.stdout.write(f"\r    Downloaded: {mb_curr:5.2f} MB")
                        sys.stdout.flush()

            print(f"\n    Successfully downloaded to: {target_path}")
            return
        except Exception as e:
            print(f"    [!] Failed to download from {url}: {e}")
            if os.path.exists(target_path):
                try:
                    os.remove(target_path)
                except Exception:
                    pass

    raise RuntimeError(f"Could not download {filename} from any mirror!")


def extract_gz_files():
    print("\n[+] Extracting .gz archives into raw IDX format...")
    for gz_filename in FILES:
        gz_path = os.path.join(BASE_DIR, gz_filename)
        uncompressed_filename = gz_filename[:-3]  # remove .gz
        uncompressed_path = os.path.join(BASE_DIR, uncompressed_filename)

        if not os.path.exists(uncompressed_path) or os.path.getsize(uncompressed_path) == 0:
            print(f"    Extracting {gz_filename} -> {uncompressed_filename}...")
            with gzip.open(gz_path, 'rb') as f_in:
                with open(uncompressed_path, 'wb') as f_out:
                    f_out.write(f_in.read())
            print(f"    Extracted size: {os.path.getsize(uncompressed_path):,} bytes")
        else:
            print(f"[i] Raw IDX file already exists: {uncompressed_filename}")


def parse_idx_labels(file_path):
    with open(file_path, 'rb') as f:
        magic, num_items = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid magic number {magic} in label file {file_path}")
        labels = list(f.read(num_items))
    return labels


def parse_idx_images_header(file_path):
    with open(file_path, 'rb') as f:
        magic, num_images, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid magic number {magic} in image file {file_path}")
    return num_images, rows, cols


def verify_and_analyze():
    print("\n" + "=" * 65)
    print("           FASHION-MNIST DATASET VERIFICATION")
    print("=" * 65)

    train_img_path = os.path.join(BASE_DIR, "train-images-idx3-ubyte")
    train_lbl_path = os.path.join(BASE_DIR, "train-labels-idx1-ubyte")
    test_img_path = os.path.join(BASE_DIR, "t10k-images-idx3-ubyte")
    test_lbl_path = os.path.join(BASE_DIR, "t10k-labels-idx1-ubyte")

    num_train_imgs, tr_rows, tr_cols = parse_idx_images_header(train_img_path)
    train_labels = parse_idx_labels(train_lbl_path)

    num_test_imgs, te_rows, te_cols = parse_idx_images_header(test_img_path)
    test_labels = parse_idx_labels(test_lbl_path)

    print(f"[OK] Training Images: {num_train_imgs:,} (resolution: {tr_rows}x{tr_cols})")
    print(f"[OK] Training Labels: {len(train_labels):,}")
    print(f"[OK] Test Images:     {num_test_imgs:,} (resolution: {te_rows}x{te_cols})")
    print(f"[OK] Test Labels:     {len(test_labels):,}")

    train_counts = Counter(train_labels)
    test_counts = Counter(test_labels)

    csv_path = os.path.join(BASE_DIR, "fashion_mnist_class_counts.csv")
    rows = []
    print("\nPer-Class Sample Counts:")
    print(" Class | Label Name       | Train Count | Test Count | Total Count | % of Dataset")
    print("-------|------------------|-------------|------------|-------------|-------------")
    for digit in range(10):
        name = CLASS_NAMES.get(digit, "Unknown")
        tr = train_counts[digit]
        te = test_counts[digit]
        tot = tr + te
        pct = (tot / (num_train_imgs + num_test_imgs)) * 100
        print(f"   {digit:2d}  | {name:<16} |    {tr:6,d}   |   {te:6,d}   |   {tot:6,d}    |   {pct:5.2f}%")
        rows.append({
            'class_id': digit,
            'class_name': name,
            'train_count': tr,
            'test_count': te,
            'total_count': tot,
            'percentage': f"{pct:.2f}%"
        })

    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['class_id', 'class_name', 'train_count', 'test_count', 'total_count', 'percentage'])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[OK] Summary CSV saved: {csv_path}")
    print("=" * 65)


if __name__ == "__main__":
    for fname in FILES:
        p = os.path.join(BASE_DIR, fname)
        download_file(fname, p)

    extract_gz_files()
    verify_and_analyze()
