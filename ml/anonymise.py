from pathlib import Path
import pandas as pd

for path in (Path(__file__).resolve().parents[1] / "data").glob("*.csv"):
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    if "school_id" not in d.columns:
        continue
    names = sorted(d.school_id.unique())
    if all(n.startswith("School ") for n in names):
        continue
    d["school_id"] = d.school_id.map({n: f"School {chr(65 + i)}" for i, n in enumerate(names)})
    d.to_csv(path, index=False)
    print(path.name, "->", len(names), "schools renamed")