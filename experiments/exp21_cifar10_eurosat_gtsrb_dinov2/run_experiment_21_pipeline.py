"""
EXPERIMENT 21: MASTER END-TO-END PIPELINE RUNNER
=================================================
Executes:
  Stage 3: 03_measure_dataset_manifold_characteristics.py
  Stage 4: 04_run_all_generative_oversampling.py
  Stage 5: 05_run_mentor_geometric_verification.py
  Stage 6: 06_run_multiseed_downstream_benchmark.py
  Stage 7: 07_synthesize_results_matrix_and_analysis.py
  Stage 8: 08_generate_master_publication_figures.py
  Stage 9: 09_decode_and_save_synthetic_images.py
  Stage 10: 10_run_image_level_resnet18_benchmark.py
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
EXP21_DIR = os.path.join(BASE_DIR, "experiments", "exp21_cifar10_eurosat_gtsrb_dinov2")
SCRIPTS_DIR = os.path.join(EXP21_DIR, "scripts")

scripts = [
    ("Stage 3: Measure Manifold Intrinsic Characteristics", os.path.join(SCRIPTS_DIR, "03_measure_dataset_manifold_characteristics.py")),
    ("Stage 4: Generative Oversampling (M1-M4, DeepSMOTE, RAE)", os.path.join(SCRIPTS_DIR, "04_run_all_generative_oversampling.py")),
    ("Stage 5: Mentor Geometric Verification Suite", os.path.join(SCRIPTS_DIR, "05_run_mentor_geometric_verification.py")),
    ("Stage 6: Multi-Seed Downstream Classification Benchmark", os.path.join(SCRIPTS_DIR, "06_run_multiseed_downstream_benchmark.py")),
    ("Stage 7: Synthesize Results Matrix & Master Report", os.path.join(SCRIPTS_DIR, "07_synthesize_results_matrix_and_analysis.py")),
    ("Stage 8: Generate Master Publication Figures", os.path.join(SCRIPTS_DIR, "08_generate_master_publication_figures.py")),
    ("Stage 9: Decode Synthetic Latents to Native PNG Images", os.path.join(SCRIPTS_DIR, "09_decode_and_save_synthetic_images.py")),
    ("Stage 10: Raw Image-Level ResNet-18 Benchmark", os.path.join(SCRIPTS_DIR, "10_run_image_level_resnet18_benchmark.py"))
]

def main():
    print("=" * 80)
    print("EXPERIMENT 21: EXECUTING COMPLETE END-TO-END BENCHMARK PIPELINE")
    print("=" * 80)
    t_start = time.time()

    for desc, script_path in scripts:
        print(f"\n" + "=" * 80)
        print(f">>> Running {desc}...")
        print("=" * 80)
        t_s = time.time()
        res = subprocess.run([sys.executable, script_path], capture_output=False)
        if res.returncode != 0:
            print(f"[ERROR] Script failed: {script_path}")
            sys.exit(res.returncode)
        print(f"  ✓ {desc} finished in {time.time()-t_s:.1f}s")

    elapsed = time.time() - t_start
    print("\n" + "=" * 80)
    print(f"[ALL EXPERIMENT 21 STAGES COMPLETED SUCCESSFULLY IN {elapsed:.1f}s]")
    print("=" * 80)

if __name__ == "__main__":
    main()
