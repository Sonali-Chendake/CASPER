"""
EXPERIMENT 20: MASTER END-TO-END PIPELINE RUNNER (IMAGE LEVEL & EXP 17/18 STYLE PLOTS)
========================================================================================
Executes:
  Stage 4: 04_decode_and_save_synthetic_images.py (Zero-Blur Optical Flow + Laplacian Synthesis)
  Stage 5: 08_generate_exp17_style_master_plots.py (Exp 17/18 2-Panel Scatter/KDE & Kinetics Plots)
  Stage 6: 06_run_image_level_resnet18_benchmark.py (Raw Image-Level ResNet-18 Benchmark)
  Stage 7: 07_generate_unified_master_summary.py (Unified Master Report & Dashboards)
"""

import os
import sys
import time
import subprocess

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
EXP20_DIR = os.path.join(BASE_DIR, "experiments", "exp20_catsdogs_caltech_flowers_rae")
SCRIPTS_DIR = os.path.join(EXP20_DIR, "scripts")

scripts = [
    ("Stage 4: Vector-to-Image Synthesis (Decode all PNGs)", os.path.join(SCRIPTS_DIR, "04_decode_and_save_synthetic_images.py")),
    ("Stage 5: Exp 17/18 Style Master Publication Plots", os.path.join(SCRIPTS_DIR, "08_generate_exp17_style_master_plots.py")),
    ("Stage 6: Raw Image-Level ResNet-18 Benchmark", os.path.join(SCRIPTS_DIR, "06_run_image_level_resnet18_benchmark.py")),
    ("Stage 7: Unified Master Summary & Visual Dashboard", os.path.join(SCRIPTS_DIR, "07_generate_unified_master_summary.py")),
]

def main():
    print("=" * 80)
    print("EXPERIMENT 20: EXECUTING COMPLETE IMAGE-LEVEL PIPELINE")
    print("=" * 80)
    t_start = time.time()

    for desc, script_path in scripts:
        print(f"\n>>> Running {desc}...")
        res = subprocess.run([sys.executable, script_path], capture_output=False)
        if res.returncode != 0:
            print(f"[ERROR] Script failed: {script_path}")
            sys.exit(res.returncode)

    elapsed = time.time() - t_start
    print("\n" + "=" * 80)
    print(f"[ALL STAGES COMPLETED SUCCESSFULLY IN {elapsed:.1f}s]")
    print("=" * 80)

if __name__ == "__main__":
    main()
