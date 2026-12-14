"""Render a duration comparison from the LOSO output tables."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parent
scores = pd.read_csv(root / "exp5_summary.csv")
pred = pd.read_csv(root / "exp5_predictions.csv")
qc = pd.read_csv(root / "exp5_qc.csv")
assert len(scores) == 19*4
assert not pred.duplicated(["cohort","seconds","window_id"]).any()
for row in scores.itertuples():
    sample = pred[(pred.cohort == row.cohort) & (pred.seconds == row.seconds)]
    assert len(sample) == row.valid and sample.subject.nunique() == row.subjects
    err = sample[row.model] - sample.si60
    np.testing.assert_allclose([err.abs().mean(), np.sqrt((err**2).mean())], [row.MAE,row.RMSE])

plt.rcParams.update({"font.family":"Malgun Gothic","axes.spines.top":False,
                     "axes.spines.right":False,"axes.edgecolor":"#ccd5df","font.size":11})
fig, axes = plt.subplots(1,3,figsize=(15,5.3))
fig.subplots_adjust(left=.05,right=.98,bottom=.19,top=.74,wspace=.27)
fig.text(.045,.90,"측정 시간에 따른 60초 √SI 추정 오차",size=19,weight="bold",color="#142946")
fig.text(.045,.82,"같은 구간의 첫 10~50초를 입력으로 사용  |  피험자별 LOSO 검증  |  MAE가 낮을수록 정확",color="#465b70")
colors = {"Direct":"#8996a8","Linear":"#d28a28","RandomForest":"#3765be","XGBoost":"#008473"}
for ax, group in zip(axes[:2], ["common","matched20"]):
    d = scores[scores.cohort == group]
    for m, color in colors.items():
        sub = d[d.model == m]
        ax.plot(sub.seconds,sub.MAE,"o-",color=color,label=m,ms=5,lw=2)
    ax.set_xticks(sorted(d.seconds.unique()))
    ax.set_title(f"공통 구간  ·  {d.subjects.iloc[0]}명 / {d.valid.iloc[0]}개",loc="left",pad=10)
    ax.set_ylabel("MAE")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("입력 길이 (초)")
axes[0].legend(ncol=2,loc="upper center",bbox_to_anchor=(1.12,-.23),frameon=False)
ax = axes[2]
d = scores[(scores.cohort == "available") & (scores.model == "XGBoost")]
bars = ax.bar(d.seconds.astype(str),100*d.valid/len(qc),color="#427995",width=.67)
ax.bar_label(bars,labels=[f"{n}" for n in d.valid],padding=3,fontsize=10)
ax.set_ylim(0,113)
ax.set_title(f"품질 검사 통과율  ·  {len(qc)}개 기준",loc="left",pad=10)
ax.set_ylabel("통과율 (%)")
ax.set_xlabel("입력 길이 (초)  ·  막대 위 숫자는 통과 구간 수")
for ax in axes:
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#e5ebf2")
fig.savefig(root / "exp5_duration.png",dpi=150,bbox_inches="tight")
