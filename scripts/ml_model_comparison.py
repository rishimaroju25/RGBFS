"""Early-warning model comparison: logistic regression vs. random forest vs. gradient boosting.

Same target, test days, walk-forward folds (yearly refit, 20-day purge) and
alert rule (90th percentile of training probabilities) as notebook 14, so the
tree models are compared fairly with the logistic models in the report.
Hyperparameters are fixed in advance (not tuned on the test years).

Run from the repo root:  python scripts/ml_model_comparison.py
Writes notebooks/outputs/rishi_week8/ml_models/.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

CODE_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("RGBFS_DATA_ROOT", CODE_ROOT))
sys.path.insert(0, str(CODE_ROOT))
from src import alerts as al  # noqa: E402

PROC = DATA_ROOT / "data" / "processed"
OUT = CODE_ROOT / "notebooks" / "outputs" / "rishi_week8" / "ml_models"
OUT.mkdir(parents=True, exist_ok=True)

# ---- same data as notebook 14 ----
panel = pd.read_parquet(PROC / "daily_panel.parquet").sort_index()
panel.index = pd.to_datetime(panel.index)
cal = panel.index
labels = pd.read_parquet(PROC / "stress_labels_daily.parquet")
label_end = labels["stress"].last_valid_index()
episodes = al.load_episodes(DATA_ROOT / "docs" / "stress_periods.csv")
masks = al.episode_masks(cal, episodes, horizon=al.HORIZON, label_end=label_end)
base = pd.DataFrame(index=cal)
base["vix"] = panel["VIXCLS"].ffill(limit=3)
base["vix_chg20"] = base["vix"] - base["vix"].shift(20)
base["rv20"] = panel["SPY_ret"].rolling(20).std() * np.sqrt(252)
anom = pd.read_parquet(PROC / "features" / "anomaly_network_daily.parquet").reindex(cal)
Z = ["z_avg_corr", "z_absorption", "z_avg_corr_chg", "z_absorption_chg", "z_composite"]
SENT = ["mdna_sentiment", "mdna_tone_change"]
data = masks.join(base).join(anom[Z + ["if_score"]]).join(
    pd.read_parquet(PROC / "features" / "sec_sentiment_market_daily.parquet").reindex(cal)[SENT])

BASE = ["vix", "vix_chg20", "rv20"]
ALL = BASE + Z + ["if_score"] + SENT
SEED = 2302


def rf():
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=20, max_features="sqrt",
                                  class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)


def gb():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                          min_samples_leaf=40, l2_regularization=1.0,
                                          class_weight="balanced", random_state=SEED)


RUNS = {
    "Logistic, VIX + volatility (baseline)": (BASE, None),
    "Logistic, all features": (ALL, None),
    "Random forest, VIX + volatility": (BASE, rf),
    "Random forest, all features": (ALL, rf),
    "Gradient boosting, VIX + volatility": (BASE, gb),
    "Gradient boosting, all features": (ALL, gb),
}

common = data.dropna(subset=BASE + Z).index  # same row set as notebook 14
preds = {k: al.walk_forward_classifier(data.loc[common], f, first_test_year=2010, make_model=m)
         for k, (f, m) in RUNS.items()}
test_days = sorted(set.intersection(*[set(p.index) for p in preds.values()]))
preds = {k: v.loc[test_days] for k, v in preds.items()}

metrics = pd.DataFrame({k: al.classifier_metrics(v) for k, v in preds.items()}).T
rows = []
for name, p in preds.items():
    flag = p["alert"].reindex(cal)
    inside = cal[(cal >= p.index.min()) & (cal <= p.index.max())]
    flag[flag.isna() & cal.isin(inside)] = 0
    r = al.summarize_signal(name, flag, episodes, start_col="start")
    rows.append({"model": name, "episodes_scored": r["episodes_scored"], "warned_early": r["warned_early"],
                 "false_alarms_per_year": r["false_alarms_per_year"]})
lead = pd.DataFrame(rows).set_index("model")
table = metrics.join(lead)
print("Test days:", len(test_days), test_days[0].date(), "to", test_days[-1].date())
print(table.round(4).to_string())
table.to_csv(OUT / "model_comparison.csv")

# Confusion matrix of the selected (baseline) model and RF feature importance from the last fold
sel = preds["Logistic, VIX + volatility (baseline)"]
cm = pd.crosstab(sel["target"].astype(int), sel["alert"], rownames=["actual"], colnames=["alert"])
cm.to_csv(OUT / "confusion_baseline.csv"); print(cm)

pos = pd.Series(np.arange(len(data.loc[common])), index=common)
last = test_days[-1].year
origin = pos[common[common.year == last][0]]
tr = data.loc[common][(pos + al.HORIZON < origin) & data.loc[common].eligible.eq(1)].dropna(subset=ALL + ["target"])
from sklearn.inspection import permutation_importance  # noqa: E402
m = rf().fit(tr[ALL], tr.target.astype(int))
imp = pd.Series(m.feature_importances_, index=ALL).sort_values(ascending=False)
imp.to_csv(OUT / "rf_feature_importance_last_fold.csv"); print(imp.round(3))

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
trb = tr.dropna(subset=BASE)
coef = pd.Series(LogisticRegression(class_weight="balanced", max_iter=2000)
                 .fit(StandardScaler().fit_transform(trb[BASE]), trb.target.astype(int)).coef_[0], index=BASE)
coef.to_csv(OUT / "baseline_logit_coefficients_last_fold.csv"); print(coef.round(3))
