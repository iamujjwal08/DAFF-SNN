"""Parse CHB-MIT chbXX-summary.txt seizure annotations."""
import re
from pathlib import Path


def parse_summary(path) -> dict:
    """Return {edf_file_name: [(onset_s, offset_s), ...]}; raises on inconsistent counts."""
    text = Path(path).read_text(errors="ignore")
    out = {}
    for block in re.split(r"(?=File Name:)", text):
        name = re.search(r"File Name:\s*(\S+\.edf)", block)
        if not name:
            continue
        starts = re.findall(r"Seizure\s*\d*\s*Start Time:\s*(\d+)\s*seconds", block)
        ends = re.findall(r"Seizure\s*\d*\s*End Time:\s*(\d+)\s*seconds", block)
        count = re.search(r"Number of Seizures in File:\s*(\d+)", block)
        if len(starts) != len(ends) or (count and int(count.group(1)) != len(starts)):
            raise ValueError(f"{path}: inconsistent seizure annotation for {name.group(1)}")
        events = [(float(s), float(e)) for s, e in zip(starts, ends)]
        if any(e <= s for s, e in events):
            raise ValueError(f"{path}: seizure end before start in {name.group(1)}")
        out[name.group(1)] = events
    return out
