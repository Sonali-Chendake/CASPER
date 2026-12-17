"""
EXPERIMENT 19: MASTER ORCHESTRATOR PIPELINE
===========================================
Executes the full end-to-end pipeline for Experiment 19:
  - DeepSMOTE vs Faithful RAE Benchmark on CarDD 2-Class Dataset (1:1 Parity)
  - Complexity Benchmarking Suite (Referenced from Experiment 18)
  - Publication-Grade Plotting Suite (Referenced from Experiments 17 & 18)
"""

import os
import sys
import time
import subprocess

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.join(BASE_DIR, "scripts")

scripts_sequence = [
    ("Step 1: Dataset & DINOv2 Preparation", "01_prepare_cardd_dataset_and_embeddings.py"),
    ("Step 2: Train DeepSMOTE ConvAE ('My Method')", "02_train_custom_deepsmote_conv_ae.py"),
    ("Step 3: Train Faithful Original RAE", "03_train_faithful_rae_cardd.py"),
    ("Step 4: Synthetic Sample Generation (425 samples each)", "04_generate_and_decode_samples.py"),
    ("Step 5: Mentor Diagnostic Verification Suite", "05_evaluate_mentor_requirements.py"),
    ("Step 6: Downstream 10-Fold Image-Level ResNet-18 Benchmark", "06_run_image_level_resnet18_benchmark.py"),
    ("Step 7: Complexity & Resource Utilization Benchmark", "07_run_complexity_benchmark.py"),
    ("Step 8: Master Publication-Grade Visual Plotting Suite", "08_plot_master_visuals.py"),
]

print("=" * 80)
print("EXPERIMENT 19: MASTER PIPELINE EXECUTION")
print("Title: DeepSMOTE vs Faithful RAE Benchmark on CarDD 2-Class Dataset (1:1 Parity)")
print("=" * 80)

t0_total = time.time()

for title, fname in scripts_sequence:
    fpath = os.path.join(SCRIPTS_DIR, fname)
    print(f"\n" + "-" * 80)
    print(f"STARTING: {title}")
    print(f"Script: {fpath}")
    print("-" * 80)
    
    t0_step = time.time()
    res = subprocess.run([sys.executable, fpath], check=True)
    elapsed_step = time.time() - t0_step
    print(f"[COMPLETED] {title} in {elapsed_step:.2f}s")

elapsed_total = time.time() - t0_total
print("\n" + "=" * 80)
print(f"EXPERIMENT 19 PIPELINE COMPLETE! Total Time: {elapsed_total/60.0:.2f} minutes")
print("=" * 80)
