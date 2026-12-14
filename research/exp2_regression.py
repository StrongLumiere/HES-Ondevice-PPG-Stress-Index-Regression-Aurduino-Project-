"""Experiment 2. Run in Python 3.11 from the project directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from wesad_xy import pulse_ticks, PPG_HZ
from exp1_direct import run_exp1, metrics


def features(wave, direct):
    ms = pulse_ticks(wave) * (1000 / PPG_HZ)
    diff = np.diff(ms)
    return dict(si30=direct, mean_ms=ms.mean(), bpm=60000 / ms.mean(),
                rmssd_ms=np.sqrt(np.mean(diff**2)), sdsd_ms=diff.std(ddof=1),
                median_ms=np.median(ms), mean_instant_bpm=(60000 / ms).mean(),
                min_bpm=60000 / ms.max(), max_ms=ms.max())


def make_models():
    return {
        "Linear": make_pipeline(StandardScaler(), LinearRegression()),
        "RandomForest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                               random_state=42, n_jobs=2),
        "XGBoost": XGBRegressor(n_estimators=150, learning_rate=0.05, max_depth=3,
                                 objective="reg:squarederror", random_state=42, n_jobs=2)
    }


def run():
    path = ROOT / "wesad_xy_ppg.npz"
    windows = run_exp1(path)[0]
    original = pd.read_csv(ROOT / "exp1_windows.csv", index_col="window_id")
    pd.testing.assert_frame_equal(windows, original, check_names=False, check_exact=False,
                                  rtol=1e-7, atol=1e-9)
    df = windows.dropna(subset=["si30", "si60"]).drop(columns="error").copy()
    df.index.name = "window_id"
    with np.load(path) as d:
        waves = d["X"][df.index]
    X = pd.DataFrame([features(w, v) for w, v in zip(waves, df.si30)], index=df.index)
    models = make_models()
    splits = list(LeaveOneGroupOut().split(X, groups=df.subject))
    for train, test in splits:
        assert set(df.subject.iloc[train]).isdisjoint(df.subject.iloc[test])
    assert np.array_equal(np.sort(np.concatenate([te for _, te in splits])), np.arange(len(df)))
    for name, model in models.items():
        df[name] = cross_val_predict(model, X, df.si60, cv=splits)
        assert np.isfinite(df[name]).all()
    rows = []
    for name in ["si30", *models]:
        trial = df.assign(si30=df[name])
        for scope, groups in [("overall", [("All", trial)]),
                              ("condition", trial.groupby("condition")),
                              ("subject", trial.groupby("subject"))]:
            for group, part in groups:
                rows.append(dict(model="Direct" if name == "si30" else name,
                                 scope=scope, group=group, **metrics(part)))
    scores = pd.DataFrame(rows)
    X.to_csv(ROOT / "exp2_features.csv")
    df.to_csv(ROOT / "exp2_predictions.csv")
    scores.to_csv(ROOT / "exp2_metrics.csv", index=False)
    print(scores[scores.scope != "subject"].round(4).to_string(index=False))
    return df, scores


if __name__ == "__main__":
    run()
