
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

RESULTS = ROOT / "reports" / "final_evaluation"

datasets = ["business", "economy", "combined"]

frames = []

for dataset in datasets:
    path = RESULTS / dataset / "test_metrics.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    frames.append(df)

comparison = pd.concat(frames, ignore_index=True)

output = RESULTS / "final_test_model_comparison.csv"
comparison.to_csv(output, index=False)

print("\nFINAL TEST MODEL COMPARISON")
print(comparison.to_string(index=False))

print(f"\nSaved: {output}")
