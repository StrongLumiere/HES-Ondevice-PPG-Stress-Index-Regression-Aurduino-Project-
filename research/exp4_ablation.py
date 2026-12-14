"""Matched LOSO feature ablation, using the same settings as Experiment 2."""
from exp2_regression import (ROOT, np, pd, make_models, features, run_exp1,
                             LeaveOneGroupOut, cross_val_predict, metrics)


def run():
    path = ROOT / "wesad_xy_ppg.npz"
    df = run_exp1(path)[0].dropna(subset=["si30", "si60"]).drop(columns="error")
    df.index.name = "window_id"
    prev = pd.read_csv(ROOT / "exp2_predictions.csv", index_col="window_id")
    pd.testing.assert_frame_equal(df, prev[df.columns], check_exact=False)
    with np.load(path) as data:
        X = pd.DataFrame([features(w, s) for w, s in zip(data["X"][df.index], df.si30)],
                         index=df.index)
    pd.testing.assert_frame_equal(X, pd.read_csv(ROOT / "exp2_features.csv",
                                                index_col="window_id"), check_exact=False)
    splits = list(LeaveOneGroupOut().split(X, groups=df.subject))
    for tr, te in splits:
        assert set(df.subject.iloc[tr]).isdisjoint(df.subject.iloc[te])
    assert len(splits) == 15 and len(X) == 338
    assert np.array_equal(np.sort(np.concatenate([te for _, te in splits])), np.arange(len(X)))
    sets = {"Full": X, "SI_only": X[["si30"]], "PPI_only": X.drop(columns="si30")}
    rows = []
    predictions = df.copy()

    def score(name, subset, values):
        trial = df.assign(si30=values)
        for scope, groups in [("overall", [("All", trial)]),
                              ("condition", trial.groupby("condition")),
                              ("subject", trial.groupby("subject"))]:
            for group, part in groups:
                rows.append(dict(model=name, inputs=subset, scope=scope,
                                 group=group, **metrics(part)))

    score("Direct", "Unadjusted", df.si30)
    for subset, inputs in sets.items():
        for name, model in make_models().items():
            yhat = cross_val_predict(model, inputs, df.si60, cv=splits)
            assert np.isfinite(yhat).all()
            if subset == "Full":
                np.testing.assert_allclose(yhat, prev[name], rtol=1e-6, atol=1e-7)
            predictions[f"{name}_{subset}"] = yhat
            score(name, subset, yhat)
            print(subset, name, "done", flush=True)
    scores = pd.DataFrame(rows)
    comparison = scores[scores.model != "Direct"].pivot(
        index=["model", "scope", "group"], columns="inputs", values="MAE")
    for key in ("PPI_only", "SI_only"):
        comparison[key + "_minus_full"] = comparison[key] - comparison.Full
    predictions.to_csv(ROOT / "exp4_predictions.csv")
    scores.to_csv(ROOT / "exp4_metrics.csv", index=False)
    comparison.to_csv(ROOT / "exp4_mae.csv")
    print(scores[scores.scope == "overall"].round(4).to_string(index=False))
    return predictions, scores


if __name__ == "__main__":
    run()
