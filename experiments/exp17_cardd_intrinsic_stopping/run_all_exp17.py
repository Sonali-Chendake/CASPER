"""
EXPERIMENT 17: MASTER WORKFLOW RUNNER
=====================================
Executes the remaining downstream visual, evaluation, synthesis, and presentation stages
once the core pipeline finishes.
"""

import os
import sys
import subprocess
import time

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.join(BASE_DIR, "scripts")

def run_script(script_name, desc):
    print("\n" + "=" * 90)
    print(f"RUNNING: {desc} ({script_name})")
    print("=" * 90)
    t0 = time.time()
    path = os.path.join(SCRIPTS_DIR, script_name)
    res = subprocess.run([sys.executable, path], cwd=BASE_DIR)
    elapsed = time.time() - t0
    if res.returncode != 0:
        print(f"[ERROR] {script_name} failed with exit code {res.returncode}")
        sys.exit(res.returncode)
    print(f"[SUCCESS] {script_name} finished in {elapsed:.2f}s.")

if __name__ == "__main__":
    run_script("generate_combined_scatter_and_distribution.py", "Combined Scatter and Distribution Plots")
    run_script("plot_experiment_17_visuals.py", "Publication Visual Plots Suite")
    run_script("evaluate_mentor_requirements_exp17.py", "Mentor 5 Validation Requirements Suite")
    run_script("generate_all_images_and_strips_exp17.py", "All-Methods Photorealistic Image & Provenance Strip Synthesis")
    run_script("build_master_experiment_17_presentation.py", "21-Slide Master PowerPoint Presentation")
    print("\n" + "#" * 90)
    print("EXPERIMENT 17 WORKFLOW FULLY COMPLETED!")
    print("#" * 90)
