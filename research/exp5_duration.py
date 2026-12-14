"""Compare prefix lengths on matched windows and on each duration's valid windows."""
from exp2_regression import (ROOT, np, pd, features, make_models, LeaveOneGroupOut,
                             cross_val_predict, metrics, PPG_HZ)
from exp5_windows import restore
from wesad_xy import ppg_target

DURATIONS = (10, 15, 20, 25, 30, 40, 50)


def prepare():
    cache = ROOT / "exp5_ppg60.npz"
    if not cache.exists():
        restore()
    df = pd.read_csv(ROOT / "exp1_windows.csv", index_col="window_id")
    with np.load(cache) as data:
        np.testing.assert_array_equal(data["subject"], df.subject)
        np.testing.assert_array_equal(data["start_sec"], df.start_sec)
        np.testing.assert_allclose(data["y"], df.si60, rtol=1e-14)
        # Use original full-precision targets so tied tree splits match Experiment 2.
        df["si60"] = data["y"]
        waves = data["waves"]
    assert np.array_equal(df.index, np.arange(len(waves)))
    sets = {}
    qc = df[["subject", "condition", "start_sec"]].copy()
    for t in DURATIONS:
        rows = {}
        for j, wave in enumerate(waves[:, :t*PPG_HZ]):
            value = ppg_target(wave)
            if value is not None:
                rows[j] = features(wave, value[0])
        X = pd.DataFrame.from_dict(rows, orient="index").rename(columns={"si30":"direct"})
        if t == 30:
            np.testing.assert_allclose(X.direct, df.si30.dropna())
            assert X.index.equals(df.si30.dropna().index)
        sets[t] = X
        qc[str(t)] = df.index.isin(X.index)
    qc["common"] = qc[list(map(str, DURATIONS))].all(axis=1)
    qc.to_csv(ROOT / "exp5_qc.csv")
    print(qc.iloc[:, 3:].sum(), flush=True)
    return df.drop(columns=["si30", "error"]), sets, qc.index[qc.common]


def predict(pair):
    X, part = pair
    folds = list(LeaveOneGroupOut().split(X, groups=part.subject))
    return {name: cross_val_predict(model, X, part.si60, cv=folds)
            for name, model in make_models().items()}


def run():
    from concurrent.futures import ProcessPoolExecutor
    df, sets, common = prepare()
    prev = pd.read_csv(ROOT / "exp2_predictions.csv", index_col="window_id")
    results, rows = [], []
    for cohort in ("available", "common", "matched20"):
        order = (30, 10, 15, 20, 25, 40, 50)
        if cohort == "matched20":
            order = DURATIONS[2:]
            common = df.index
            for t in order:
                common = common.intersection(sets[t].index)
        tasks = []
        for t in order:
            X = sets[t] if cohort == "available" else sets[t].loc[common]
            part = df.loc[X.index].copy()
            splits = list(LeaveOneGroupOut().split(X, groups=part.subject))
            assert len(splits) == (14 if cohort == "common" or t == 10 else 15)
            for tr, te in splits:
                assert set(part.subject.iloc[tr]).isdisjoint(part.subject.iloc[te])
            assert np.array_equal(np.sort(np.concatenate([te for _,te in splits])), np.arange(len(X)))
            tasks.append((X, part))
        with ProcessPoolExecutor(max_workers=4) as pool:
            predictions = list(pool.map(predict, tasks))
        for t, (X, part), models in zip(order, tasks, predictions):
            part["Direct"] = X.direct
            for name, values in models.items():
                part[name] = values
                assert np.isfinite(part[name]).all()
                if cohort == "available" and t == 30:
                    np.testing.assert_allclose(part[name], prev[name], rtol=1e-6, atol=1e-7)
            results.append(part.assign(seconds=t, cohort=cohort))
            for name in ["Direct", *models]:
                trial = part.assign(si30=part[name])
                for scope, groups in [("overall", [("All", trial)]),
                                      ("condition", trial.groupby("condition")),
                                      ("subject", trial.groupby("subject"))]:
                    for group, block in groups:
                        rows.append(dict(cohort=cohort, seconds=t, model=name, scope=scope,
                                         group=group, **metrics(block)))
            print(cohort, t, len(X), flush=True)
        scores = pd.DataFrame(rows).sort_values(["cohort", "seconds", "model"])
        scores.to_csv(ROOT / "exp5_metrics.csv", index=False)
        scores[scores.scope == "overall"].to_csv(ROOT / "exp5_summary.csv", index=False)
        pd.concat(results).to_csv(ROOT / "exp5_predictions.csv", index_label="window_id")
    return scores


if __name__ == "__main__":
    run()
