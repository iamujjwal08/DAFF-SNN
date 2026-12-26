from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[1]

MAT_FILES = [
    ROOT / "data" / "contaminated_mat" / "Contaminated_Data.mat",
    ROOT / "results" / "denoised_mat" / "Denoised_Data_TVD.mat",
]

def inspect_mat(path):
    print("\n" + "=" * 70)
    print("FILE:", path)
    print("=" * 70)

    if not path.exists():
        print("FILE NOT FOUND")
        return

    try:
        data = loadmat(path)
    except NotImplementedError:
        print("MATLAB v7.3/HDF5 file: inspect with h5py.")
        return
    except Exception as exc:
        print("Could not read file:", exc)
        return

    keys = [
        key for key in data.keys()
        if not key.startswith("__")
    ]

    print("Variables found:", len(keys))

    for key in keys:
        value = data[key]
        print(f"\nVariable: {key}")
        print("Type:", type(value))
        print("Shape:", getattr(value, "shape", None))
        print("Dtype:", getattr(value, "dtype", None))

        if isinstance(value, np.ndarray) and value.dtype.kind in "biuf":
            finite = value[np.isfinite(value)]

            if finite.size:
                print("Min:", float(finite.min()))
                print("Max:", float(finite.max()))
                print("Mean:", float(finite.mean()))

        elif isinstance(value, np.ndarray):
            print("Preview:", str(value.ravel()[:10])[:300])


for path in MAT_FILES:
    inspect_mat(path)


# Inspect existing window metadata, if available
metadata_path = (
    ROOT / "results" / "synthetic_daff_snn"
    / "features" / "window_metadata.csv"
)

print("\n" + "=" * 70)
print("WINDOW METADATA")
print("=" * 70)

if metadata_path.exists():
    df = pd.read_csv(metadata_path)
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print(df.head(10).to_string(index=False))
else:
    print("Window metadata CSV not found.")