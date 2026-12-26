"""Memory-mapped access to cached windows."""
import json
from pathlib import Path
import numpy as np


class WindowStore:
    def __init__(self, processed_dir):
        self.dir = Path(processed_dir)
        f = self.dir / "processed_dataset.npz"
        if not f.exists():
            raise FileNotFoundError(f"{f} missing: run 'python main.py prepare' first")
        z = np.load(f)
        self.starts, self.labels, self.record_ids = z["starts"], z["labels"], z["record_ids"]
        self.win = int(z["window"])
        self.records = json.loads((self.dir / "records.json").read_text())
        self.patients = np.array([r["patient"] for r in self.records])[self.record_ids]

    def window(self, i) -> np.ndarray:
        r = self.records[self.record_ids[i]]
        x = np.load(self.dir / r["cache"], mmap_mode="r")    # opened per call: no handle leak
        s = self.starts[i]
        return np.array(x[:, s:s + self.win], dtype=np.float32)
