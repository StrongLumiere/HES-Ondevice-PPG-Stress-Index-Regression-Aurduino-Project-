"""Direct 30 s PPG estimate versus the overlapping 60 s reference."""
import numpy as np
import pandas as pd
from wesad_xy import ppg_target, PPG_HZ


def metrics(group):
    valid = group.dropna(subset=["si30", "si60"])
    y, pred = valid.si60, valid.si30
    error = pred - y
    ss = ((y - y.mean()) ** 2).sum()
    return dict(total=len(group), valid=len(valid), subjects=valid.subject.nunique(),
                MAE=error.abs().mean(), RMSE=np.sqrt((error**2).mean()),
                bias=error.mean(), R2=1-(error**2).sum()/ss if ss else np.nan,
                r=y.corr(pred) if min(y.nunique(), pred.nunique()) > 1 else np.nan)


def run_exp1(path="wesad_xy_ppg.npz"):
    with np.load(path) as d:
        X = d["X"]
        if X.shape != (len(d["y"]), 30 * PPG_HZ):
            raise ValueError("Expected 30 s PPG windows paired with 60 s targets")
        df = pd.DataFrame({k: d[k] for k in ["subject", "label", "start_sec"]})
        df["si60"] = d["y"]  # Both columns store square-root SI.
    df["condition"] = df.label.map({1: "Baseline", 2: "Stress", 3: "Stable", 4: "Stable"})
    df["si30"] = [(ppg_target(wave) or (np.nan,))[0] for wave in X]
    df["error"] = df.si30 - df.si60
    scores = {"Overall": metrics(df)}
    for name in ["Baseline", "Stress", "Stable"]:
        scores[name] = metrics(df[df.condition == name])
    by_subject = {s: metrics(g) for s, g in df.groupby("subject")}
    return df, pd.DataFrame.from_dict(scores, orient="index"), pd.DataFrame.from_dict(by_subject, orient="index")


if __name__ == "__main__":
    df, scores, by_subject = run_exp1()
    print(scores.round(4).to_string())
    print(by_subject.MAE.mean())
    df.to_csv("exp1_windows.csv", index_label="window_id")
    scores.to_csv("exp1_metrics.csv", index_label="condition")
    by_subject.to_csv("exp1_subjects.csv", index_label="subject")
