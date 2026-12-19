#!/usr/bin/env python3
"""
CASPER Dataset Status Checker & Automated Downloader Helper

Usage:
  python datasets/scripts/download_all_datasets.py          # Check which datasets are present
  python datasets/scripts/download_all_datasets.py --auto   # Run included downloaders (MNIST, Fashion-MNIST, Caltech-101, Flowers-17)
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("CASPER_DATA_DIR", SCRIPTS_DIR.parent)).resolve()

AUTO_SCRIPTS = [
    ("MNIST", "download_mnist.py"),
    ("Fashion-MNIST", "download_fashion_mnist.py"),
    ("Caltech-101", "download_caltech101.py"),
    ("Oxford Flowers 17", "download_flowers17.py"),
]

DATASET_CHECKS = [
    ("MNIST", DATA_ROOT / "mnist" / "train-images-idx3-ubyte.gz", "python datasets/scripts/download_mnist.py"),
    ("Fashion-MNIST", DATA_ROOT / "fashion_mnist" / "train-images-idx3-ubyte.gz", "python datasets/scripts/download_fashion_mnist.py"),
    ("Caltech-101", DATA_ROOT / "caltech-101" / "101_ObjectCategories", "python datasets/scripts/download_caltech101.py"),
    ("Oxford Flowers 17", DATA_ROOT / "oxford_flowers17" / "images_by_class", "python datasets/scripts/download_flowers17.py"),
    ("CarDD", DATA_ROOT / "CarDD", "Download via FiftyOne/HuggingFace (harpreetsahota/CarDD); see datasets/dataset_download_instructions.md"),
    ("CIFAR-10", DATA_ROOT / "cifar10" / "train.parquet", "Place CIFAR-10 train.parquet & test.parquet in datasets/cifar10/ (see datasets/dataset_download_instructions.md)"),
    ("EuroSAT RGB", DATA_ROOT / "eurosat" / "eurosat" / "2750" / "Forest", "Download EuroSAT RGB into datasets/eurosat/ (see datasets/dataset_download_instructions.md)"),
    ("GTSRB", DATA_ROOT / "gtsrb" / "train.parquet", "Place GTSRB train.parquet & test.parquet in datasets/gtsrb/ (see datasets/dataset_download_instructions.md)"),
    ("Kaggle Cats & Dogs", DATA_ROOT / "kagglecatsanddogs_5340" / "PetImages", "Download Microsoft Asirra / Kaggle Cats & Dogs into datasets/kagglecatsanddogs_5340/"),
]


def check_status() -> None:
    print(f"Checking dataset directory: {DATA_ROOT}")
    print("=" * 80)
    ready_count = 0
    for name, expected_path, hint in DATASET_CHECKS:
        exists = expected_path.exists()
        status = "READY  " if exists else "MISSING"
        if exists:
            ready_count += 1
        print(f"[{status}] {name:<18} -> {expected_path}")
        if not exists:
            print(f"          How to get it: {hint}")
    print("=" * 80)
    print(f"Summary: {ready_count}/{len(DATASET_CHECKS)} datasets found under {DATA_ROOT}.")


def run_auto_downloaders() -> None:
    env = os.environ.copy()
    env["CASPER_DATA_DIR"] = str(DATA_ROOT)
    for name, script_name in AUTO_SCRIPTS:
        script_path = SCRIPTS_DIR / script_name
        print(f"\n>>> Downloading {name} via {script_name}...")
        subprocess.run([sys.executable, str(script_path)], check=True, env=env)
    print("\nAutomated downloads complete. Re-checking dataset status:")
    check_status()


def main() -> None:
    parser = argparse.ArgumentParser(description="Check or download CASPER benchmark datasets")
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Automatically run the 4 included download scripts (MNIST, Fashion-MNIST, Caltech-101, Oxford Flowers 17).",
    )
    args = parser.parse_args()

    if args.auto:
        run_auto_downloaders()
    else:
        check_status()


if __name__ == "__main__":
    main()
