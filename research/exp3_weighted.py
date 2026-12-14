"""Experiment 3: training-fold-only inverse condition frequency weighting."""
from exp2_regression import (ROOT, run_exp1, features, metrics, np, pd, LeaveOneGroupOut,
    make_pipeline, StandardScaler, LinearRegression, RandomForestRegressor, XGBRegressor)
from sklearn.base import clone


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
    models = {
        "Linear": make_pipeline(StandardScaler(), LinearRegression()),
        "RandomForest": RandomForestRegressor(n_estimators=300, min_samples_leaf=3,
                                               random_state=42, n_jobs=2),
        "XGBoost": XGBRegressor(n_estimators=150, learning_rate=0.05, max_depth=3,
                                 objective="reg:squarederror", random_state=42, n_jobs=2)
    }
    splits = list(LeaveOneGroupOut().split(X, groups=df.subject))
    for train, test in splits:
        assert set(df.subject.iloc[train]).isdisjoint(df.subject.iloc[test])
    assert np.array_equal(np.sort(np.concatenate([te for _, te in splits])), np.arange(len(df)))
    previous = pd.read_csv(ROOT / "exp2_predictions.csv", index_col="window_id")
    pd.testing.assert_frame_equal(df, previous[df.columns], check_exact=False)
    old_X = pd.read_csv(ROOT / "exp2_features.csv", index_col="window_id")
    pd.testing.assert_frame_equal(X, old_X, check_exact=False)
    weights = []
    for train, test in splits:
        conditions = df.condition.iloc[train]
        counts = conditions.value_counts()
        assert len(counts) == 3
        factors = len(train) / (len(counts) * counts)
        w = conditions.map(factors)
        assert np.allclose(w.groupby(conditions).sum(), len(train)/3)
        for c in counts.index:
            weights.append(dict(held_out=df.subject.iloc[test[0]], condition=c,
                                n_train=len(train), count=counts[c], weight=factors[c]))
        for name, model in models.items():
            key = "linearregression__sample_weight" if name == "Linear" else "sample_weight"
            fit = clone(model).fit(X.iloc[train], df.si60.iloc[train], **{key: w.to_numpy()})
            df.loc[df.index[test], name] = fit.predict(X.iloc[test])
    assert np.isfinite(df[list(models)].values).all()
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
    old = pd.read_csv(ROOT / "exp2_metrics.csv")
    keys = ["model", "scope", "group"]
    comparison = old.merge(scores, on=keys, suffixes=("_prev","_weighted"), validate="1:1")
    assert len(comparison) == len(old) == len(scores)
    for col in ("MAE","RMSE","R2","bias","r"):
        comparison["delta_"+col] = comparison[col+"_weighted"] - comparison[col+"_prev"]
    comparison = comparison[comparison.model != "Direct"]
    comparison.to_csv(ROOT / "exp3_comparison.csv", index=False)
    pd.DataFrame(weights).to_csv(ROOT / "exp3_weights.csv", index=False)
    df.to_csv(ROOT / "exp3_predictions.csv")
    scores.to_csv(ROOT / "exp3_metrics.csv", index=False)
    print(scores[scores.scope != "subject"].round(4).to_string(index=False))
    return df, scores


if __name__ == "__main__":
    run()
