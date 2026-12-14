"""WESAD: first 30 s of BVP -> PPG-derived sqrt(SI) over the same 60 s."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

LABEL_HZ, PPG_HZ = 700, 64
SOS = butter(3, [0.5, 5], fs=PPG_HZ, btype="bandpass", output="sos")


def pulse_ticks(ppg):
    """Return accepted pulse intervals in samples, or None if QC fails."""
    if not np.isfinite(ppg).all() or np.ptp(ppg) == 0:
        return None
    filtered = sosfiltfilt(SOS, ppg)
    span = np.percentile(filtered, 95) - np.percentile(filtered, 5)
    peaks, _ = find_peaks(filtered, distance=int(np.ceil(0.30 * PPG_HZ)),
                          prominence=max(0.25 * span, 1e-9))
    if len(peaks) < 4 or peaks[-1] - peaks[0] < 0.90 * len(ppg):
        return None
    ticks = np.diff(peaks)
    ppi = ticks / PPG_HZ
    if ppi.min() < 0.30 or ppi.max() > 1.50 or np.ptp(ppi) == 0:
        return None
    return ticks


def ppg_target(ppg):
    """Return sqrt(SI) and number of pulse intervals, or None if QC fails."""
    ticks = pulse_ticks(ppg)
    if ticks is None:
        return None
    ppi = ticks / PPG_HZ
    # Fixed 50 ms bins, midpoint in seconds, lower bin wins ties.
    counts = np.bincount(ticks * 20 // PPG_HZ)
    k = counts.argmax()
    mo = (k + 0.5) / 20
    amo = 100 * counts[k] / len(ppi)
    return np.sqrt(amo / (2 * mo * np.ptp(ppi))), len(ppi)


def extract_xy(root="archive/WESAD"):
    files = sorted(Path(root).glob("S*/S*.pkl"), key=lambda p: int(p.stem[1:]))
    if not files:
        raise FileNotFoundError(root)
    X, rows = [], []
    size = 60 * LABEL_HZ
    for path in files:
        with path.open("rb") as f:
            data = pickle.load(f, encoding="latin1")
        ppg = np.asarray(data["signal"]["wrist"]["BVP"]).ravel()
        labels = np.asarray(data["label"]).ravel()
        del data
        n = min(len(labels), len(ppg)*LABEL_HZ//PPG_HZ)
        boundaries = np.r_[0, np.flatnonzero(np.diff(labels[:n])) + 1, n]
        total = kept = 0
        for a, b in zip(boundaries[:-1], boundaries[1:]):
            label = int(labels[a])
            if label not in (1, 2, 3, 4):
                continue
            for start in range(a, b-size+1, size):
                total += 1
                i = (start*PPG_HZ + LABEL_HZ-1)//LABEL_HZ
                window = ppg[i:i+60*PPG_HZ]
                wave = window[:30*PPG_HZ]
                if not np.isfinite(wave).all() or np.ptp(wave) == 0:
                    continue
                result = ppg_target(window)
                if result is None:
                    continue
                target, beats = result
                X.append(wave.astype(np.float32, copy=True))
                rows.append((path.stem, label, i/PPG_HZ, beats, target))
                kept += 1
        print(f"{path.stem}: {kept}/{total}", flush=True)
        del ppg, labels
    if not rows:
        raise ValueError("No usable windows")
    meta = pd.DataFrame(rows, columns=["subject", "label", "start_sec", "n_ppi", "sqrt_si"])
    return np.stack(X), meta.pop("sqrt_si").to_numpy(), meta

if __name__ == "__main__":
    X, y, meta = extract_xy()
    np.savez_compressed("wesad_xy_ppg.npz", X=X, y=y,
                        subject=meta.subject.to_numpy(dtype=str),
                        label=meta.label, start_sec=meta.start_sec, n_ppi=meta.n_ppi)
    print(X.shape, y.shape, meta.subject.nunique())
    print(meta.label.value_counts().sort_index())
