"""
EXPERIMENT 22: MASTER END-TO-END PIPELINE RUNNER
=================================================
Pipeline execution script for Experiment 22:
  Stage 1: Manifest indexing (confusable rigid objects & illumination taxa)
  Stage 3: Manifold intrinsic metric verification (S_cos, O_overlap)
  Stage 4: Downstream oversampling & classifier evaluation
  Stage 5: High-resolution publication taxonomy map generation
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
EXP22_DIR = os.path.join(BASE_DIR, "experiments", "exp22_balanced_taxonomy_generalization")
SCRIPTS_DIR = os.path.join(EXP22_DIR, "scripts")

scripts = [
    ("Stage 1: Build Fine-Grained Benchmark Manifests", os.path.join(SCRIPTS_DIR, "01_build_confusable_manifests.py")),
    ("Stage 3: Measure Manifold Intrinsic Characteristics", os.path.join(SCRIPTS_DIR, "03_measure_manifold_characteristics.py")),
    ("Stage 4: Downstream Generative Benchmark", os.path.join(SCRIPTS_DIR, "04_run_generative_oversampling_and_benchmark.py")),
    ("Stage 5: Generate Master 2-2-3-2 Taxonomy Map", os.path.join(SCRIPTS_DIR, "05_generate_master_taxonomy_plots.py"))
]

def main():
    print("=" * 80)
    print("EXPERIMENT 22: BALANCED TAXONOMY GENERALIZATION BENCHMARK PIPELINE")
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
    print(f"[ALL EXPERIMENT 22 STAGES COMPLETED SUCCESSFULLY IN {elapsed:.1f}s]")
    print("=" * 80)

if __name__ == "__main__":
    main()
