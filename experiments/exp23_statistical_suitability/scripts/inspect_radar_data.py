import os
import pandas as pd
import numpy as np

csv_path = os.path.join(os.environ.get("CASPER_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))), "experiments", "exp23_statistical_suitability", "results", "master_9dataset_statistical_suitability_comparison.csv")
df = pd.read_csv(csv_path)

method_map = {
    'Augmented: Feature Jitter / Mixup': 'Augmented',
    'Generated: Method 1 (Euclidean)': 'M1: Euclidean',
    'Generated: Method 2 (Cosine SLERP)': 'M2: Cosine',
    'Generated: Method 3 (Orthogonal)': 'M3: Perpendicular',
    'Generated: Method 4 (Blended)': 'M4: Cosine-Perp.',
    'Generated: DeepSMOTE': 'DeepSMOTE',
    'Generated: Faithful RAE': 'Faithful RAE'
}

df['Method_Clean'] = df['Regime / Method'].map(method_map)
df_valid = df[df['Method_Clean'].notna()].copy()

for ds in df_valid['Dataset'].unique():
    sub = df_valid[df_valid['Dataset'] == ds].copy()
    print("=== Dataset:", ds)
    for idx, row in sub.iterrows():
        m = row['Method_Clean']
        f = row['Variance Ratio F']
        d = row['Intrinsic Dim (TwoNN)']
        psi = row['Median PSI']
        auc = row['Adversarial AUC']
        f1 = row['Fisher Ratio (F1)']
        print(f"  {m:<18} | F={f:.2f} | d={d} | PSI={psi} | AUC={auc} | F1={f1}")
