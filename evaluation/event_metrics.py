"""Event-level metrics. An event is detected if any positive window overlaps it. A false alarm is
a run of back-to-back positive windows lying outside every event. Delay is measured to the END of the
first detecting window (when a causal detector could report it)."""
import numpy as np


def event_metrics(records, record_ids, starts, preds, win: int, sfreq: float):
    rows, fa, seconds = [], 0, 0.0
    for r in np.unique(record_ids):
        m = record_ids == r
        order = np.argsort(starts[m])
        t0 = starts[m][order] / sfreq
        t1 = t0 + win / sfreq
        pos = preds[m][order].astype(bool)
        seconds += len(t0) * win / sfreq
        events = records[r]["events"]
        for k, (a, b) in enumerate(events):
            hit = np.flatnonzero(pos & (t1 > a) & (t0 < b))
            rows.append(dict(recording=records[r]["name"], event=k + 1, onset_s=a, offset_s=b,
                             detected=int(len(hit) > 0),
                             delay_s=max(0.0, float(t1[hit[0]] - a)) if len(hit) else ""))
        run_end = None          # runs are built from positive windows OUTSIDE every event, so an
        for s, e, flag in zip(t0, t1, pos):     # always-positive model cannot hide its alarms
            if flag and not any(e > a and s < b for a, b in events):
                if run_end is None or s > run_end + 1e-6:
                    fa += 1
                run_end = e
    detected = sum(x["detected"] for x in rows)
    delays = [x["delay_s"] for x in rows if x["detected"]]
    summary = dict(events=len(rows), detected_events=detected, missed_events=len(rows) - detected,
                   event_sensitivity=detected / len(rows) if rows else float("nan"),
                   false_alarms=fa, hours=seconds / 3600,
                   false_alarms_per_hour=fa / (seconds / 3600) if seconds else float("nan"),
                   mean_delay_s=float(np.mean(delays)) if delays else float("nan"))
    return rows, summary
