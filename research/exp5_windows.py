"""Restore PPG only, verifying the timing and labels of the saved windows."""
from pathlib import Path
import pickle
import numpy as np
from wesad_xy import ppg_target, PPG_HZ

ROOT = Path(__file__).resolve().parent


def restore():
    with np.load(ROOT / "wesad_xy_ppg.npz") as d:
        subjects, times, X, y = (d[k] for k in ("subject", "start_sec", "X", "y"))
    waves = np.empty((len(y), 60*PPG_HZ), dtype=np.float32)
    for s in np.unique(subjects):
        with (ROOT / "archive" / "WESAD" / s / f"{s}.pkl").open("rb") as f:
            signal = pickle.load(f, encoding="latin1")["signal"]["wrist"]["BVP"].ravel()
        for j in np.flatnonzero(subjects == s):
            i = round(times[j]*PPG_HZ)
            raw = signal[i:i+60*PPG_HZ]
            np.testing.assert_allclose(ppg_target(raw)[0], y[j], rtol=1e-10)
            waves[j] = raw
        del signal
        print(s, "verified", flush=True)
    np.testing.assert_array_equal(waves[:, :30*PPG_HZ], X)
    np.savez_compressed(ROOT / "exp5_ppg60.npz", waves=waves, y=y, subject=subjects, start_sec=times)


if __name__ == "__main__":
    restore()
