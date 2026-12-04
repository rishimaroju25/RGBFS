# Model Evaluation, Backtesting, and Robustness

**Author:** Fatima (sections 1 to 8). Section 8's trailing-start table and sections 9 and 10 were completed by Rishi on December 4, 2026, because the file was cut off mid-table in every December 2 version.

## 1. What we wanted to find out

The evaluation tried to answer six questions:

- Does a model that combines several financial indicators beat a model that only uses the VIX?
- Do network anomaly features improve early warnings?
- Does sentiment from company filings add useful information?
- How much do the results change with a different volatility window or prediction horizon?
- Can the system spot stress before standard indicators cross their usual warning levels?
- Do the results still hold under a stricter walk-forward test?

## 2. Metrics

| Metric | What it measures |
|---|---|
| Accuracy | Share of all days classified correctly |
| Precision | Of the days the model flagged as stress, the share that really were stress |
| Recall | Of the real stress days, the share the model flagged |
| F1-score | A single score that balances precision and recall |
| ROC-AUC | How well the model ranks stress days above normal days (0.5 is a coin flip, 1.0 is perfect) |
| PR-AUC | Similar, but focused on the rare stress days; compare it with the share of stress days, not with 0.5 |
| False alarm rate | Share of normal days that were wrongly flagged |
| Lead time | Trading days between the first warning and the start of an episode |
| False alarms per year | How many separate alert events per year were not followed by stress |

Stress is rare, so accuracy alone can be misleading: a model that always says "no stress" would still be right most of the time. We focused mainly on recall, PR-AUC, lead time, and false alarms.

## 3. First comparison: VIX alone vs. a combined model

The first test compared a VIX-only model with a combined model that used several financial indicators (`notebooks/10_evaluation_backtesting.ipynb`).

| Metric | VIX only | Combined model |
|---|---:|---:|
| Accuracy | 0.9196 | 0.8876 |
| Precision | 0.5075 | 0.4145 |
| Recall | 0.7556 | 0.8889 |
| F1-score | 0.6071 | 0.5654 |
| ROC-AUC | 0.9479 | 0.9577 |
| PR-AUC | 0.7241 | 0.7506 |
| False alarm rate | 0.0657 | 0.1125 |

The combined model caught more stress days (recall went from about 76% to 89%) and had a slightly higher ROC-AUC and PR-AUC. The cost was more false alarms and lower precision, accuracy, and F1. This is the usual trade-off: catching more real stress means also flagging more normal days.

An important caveat is that this test asked whether a day *is* a stress day, not whether stress is *coming*. Recognizing a crisis you are already in is much easier than predicting one.

## 4. First sentiment test

The first sentiment dataset only covered five large tech companies (Apple, Amazon, Alphabet, Microsoft, and NVIDIA) in 2022. After merging it with the market indicators, there were 172 complete days: 137 for training and 35 for testing. Adding sentiment slightly improved recall and PR-AUC, but with only 35 test days, one sector, and one year, this was a feasibility check and not real evidence. It led to expanding the sentiment pipeline to 50 companies (see the NLP section).

## 5. Robustness checks

Notebook `11_robustness_checks.ipynb` tested whether the results depended on specific settings.

**Volatility window.** We rebuilt the stress labels using 10-, 21-, and 42-day volatility windows. The 10-day and 42-day labels agreed with the 21-day labels on 95.0% and 95.15% of days. The combined model generally kept higher recall, F1, and PR-AUC than the VIX-only model across windows. The 21-day results were:

| Metric | VIX only | Combined model |
|---|---:|---:|
| Recall | 0.8125 | 0.8906 |
| F1-score | 0.6209 | 0.6404 |
| ROC-AUC | 0.9451 | 0.9615 |
| PR-AUC | 0.6953 | 0.7590 |
| False alarm rate | 0.0846 | 0.0936 |

These robustness checks used a simple volatility cutoff as the label instead of the project's final episode labels, so they should be compared with each other and not with the main results.

**Prediction horizon.** We also shifted the target to predict stress 1, 5, and 10 trading days ahead. The combined model usually kept higher recall and PR-AUC, but at 5 and 10 days it had lower F1 and more false alarms than the VIX-only model. In other words, more indicators made the model more sensitive, but not more reliable, as the horizon got longer.

## 6. Walk-forward testing

The tests above used a single train/test split. A stricter approach is walk-forward testing: train only on data before a date, test on the next period, then move forward and repeat. This never lets the model learn from the future. Salah also delayed the Fed stress indexes by their publication lag, since they are released several days after the week they describe (`notebooks/outputs/salah_week5/walk_forward_comparison.csv`).

| Setup | Model | ROC-AUC | PR-AUC |
|---|---|---:|---:|
| First evaluation | VIX only | 0.9479 | 0.7241 |
| First evaluation | Combined | 0.9577 | 0.7506 |
| With publication lag | VIX only | 0.9479 | 0.7241 |
| With publication lag | Combined | 0.9512 | 0.7206 |
| Walk-forward, same-day stress | VIX only | 0.9434 | 0.7607 |
| Walk-forward, same-day stress | Combined | 0.9180 | 0.7112 |
| Walk-forward, early warning | VIX only | 0.5711 | 0.0677 |
| Walk-forward, early warning | Combined | 0.4902 | 0.0662 |

Two things stand out. First, the combined model's advantage disappeared once the publication lag and walk-forward testing were added; under walk-forward testing the VIX alone did better. Second, when the question changed from "is today stressed?" to "will stress start soon?", both models fell to around a coin flip (ROC-AUC 0.57 and 0.49), and PR-AUC was barely above the share of positive days (about 0.053). This was the most important lesson of the evaluation: spotting stress that is already happening is easy, but predicting it ahead of time is hard.

## 7. Network anomaly and sentiment models

After the November 2026 data refresh, Rishi tested whether network anomaly features and filing sentiment improve an early-warning model (`notebooks/14_anomaly_flags_in_models.ipynb`). The target was whether a stress episode starts within the next 20 trading days. The test set had 3,591 days, 180 of them positive (5.01%).

| Metric | Baseline (VIX + volatility) | + network z-scores | + z-scores and Isolation Forest | + filing sentiment |
|---|---:|---:|---:|---:|
| ROC-AUC | 0.6248 | 0.6015 | 0.4912 | 0.5392 |
| PR-AUC | 0.0896 | 0.0637 | 0.0449 | 0.0917 |
| Precision | 0.1404 | 0.0618 | 0.0521 | 0.1038 |
| Recall | 0.1833 | 0.1278 | 0.1833 | 0.1222 |
| False alarm rate | 0.0592 | 0.1023 | 0.1759 | 0.0557 |

**Network features.** Adding network z-scores lowered both ROC-AUC and PR-AUC. Adding the Isolation Forest on top dropped ROC-AUC to about 0.49 and gave the highest false alarm rate of the four models. A more complicated model was not a better one here. The network features may still be useful as a separate alarm (Section 8), even though they did not help this model.

**Sentiment features.** The sentiment model had the highest PR-AUC and the lowest false alarm rate, but the gains were small: PR-AUC went from 0.0896 to 0.0917 and the false alarm rate from 5.92% to 5.57%. At the same time, ROC-AUC fell from 0.6248 to 0.5392, precision from 14.04% to 10.38%, and recall from 18.33% to 12.22%. So the results are mixed, and we did not run a significance test, so the small PR-AUC gain could easily be noise.

## 8. Historical lead-time test

The last test scored each warning signal on the 13 historical stress episodes (`notebooks/15_alert_lead_time.ipynb`, `notebooks/outputs/rishi_week6/signal_summary.csv`). A warning counts as early if the signal first fires within the 60 trading days before an episode starts, and as late if it first fires within 10 trading days after the start. Alerts that are not followed by an episode count as false alarms.

We used two versions of the start date:

- The **original start**, based on the centered volatility window. This uses a few days of future data, so it is only usable as an answer key.
- The **trailing start**, the first day the ordinary backward-looking 21-day volatility reaches 25%. This is something you could see in real time, but it usually comes after the stress has already started.

### Original start

| Signal | Episodes | Early | Late | Missed | Median lead (days) | False alarms per year |
|---|---:|---:|---:|---:|---:|---:|
| Network anomaly | 13 | 8 | 4 | 1 | 27.5 | 0.62 |
| Network z-score only | 13 | 8 | 4 | 1 | 27.5 | 0.62 |
| VIX > 25 | 13 | 8 | 5 | 0 | 39.5 | 1.37 |
| VIX z-score ≥ 2 | 13 | 7 | 5 | 1 | 29.0 | 1.28 |
| STLFSI4 > 0 (lagged) | 13 | 8 | 3 | 2 | 41.5 | 1.14 |
| STLFSI4 > 1 (lagged) | 13 | 2 | 0 | 11 | 57.5 | 0.24 |
| MD&A tone drop | 13 | 3 | 0 | 10 | 40.0 | 0.44 |
| Risk Factors signal | 13 | 0 | 0 | 13 | n/a | 0.39 |

The network anomaly signal and VIX above 25 both warned early for 8 episodes. The network signal had fewer false alarms (0.62 per year vs. 1.37), but the VIX had a longer median lead time and did not miss any episode once late warnings are counted.

### Trailing start

| Signal | Episodes | Early | Late | Missed | Median lead (days) | False alarms per year |
|---|---:|---:|---:|---:|---:|---:|
| Network anomaly | 13 | 12 | 0 | 1 | 24.5 | 0.71 |
| Network z-score only | 13 | 12 | 0 | 1 | 24.5 | 0.71 |
| VIX > 25 | 13 | 13 | 0 | 0 | 18.0 | 1.47 |
| VIX z-score ≥ 2 | 13 | 11 | 1 | 1 | 23.0 | 1.33 |
| STLFSI4 > 0 (lagged) | 13 | 10 | 3 | 0 | 35.5 | 1.18 |
| STLFSI4 > 1 (lagged) | 13 | 2 | 3 | 8 | 60.0 | 0.28 |
| MD&A tone drop | 13 | 3 | 0 | 10 | 50.0 | 0.44 |
| Risk Factors signal | 13 | 0 | 0 | 13 | n/a | 0.39 |

With the later trailing start, almost every signal looks better, because there is more time for it to fire "before" the start. The network signal warned early for 12 of 13 episodes and VIX above 25 for all 13. The rankings stay about the same: the network signal still has roughly half the false alarms of the VIX threshold, the VIX still catches the most episodes, and the sentiment signals still miss most episodes. We treat the original start as the main result, because under the trailing start some "early" warnings arrived after the market was already falling.

### Episode by episode

Rishi also compared the network signal's first alert with the VIX's first alert for each episode (`network_vs_vix.csv`). Using the original start, the network signal fired before VIX > 25 in 4 episodes, at the same time in 1, and later in 8. So the network signal is usually not faster than the VIX; its advantage is fewer false alarms. It tended to fire early for crises that built up over several weeks (August 2007, Lehman, 2011, 2022, and the 2025 tariff selloff) and late for sudden shocks (the 2010 flash crash, February 2018, and COVID-19).

## 9. What the evaluation shows

1. **Detecting stress is easy; predicting it is hard.** Same-day models reached ROC-AUC values around 0.92 to 0.96, but every early-warning model was close to random (0.49 to 0.63).
2. **The VIX is a strong baseline.** No combination of features beat a simple VIX-and-volatility model in walk-forward testing.
3. **More features did not mean better models.** Network z-scores, the Isolation Forest, and sentiment each made the logistic model worse on most metrics.
4. **The network anomaly works better as its own alarm.** As a standalone signal it warned early for 8 of 13 episodes with about half the false alarms of VIX above 25, even though it hurt the model when added as a feature.
5. **Sentiment is a weak signal on its own.** The MD&A tone drop warned early for only 3 of 13 episodes, and the Risk Factors signal never did.

## 10. Limits of this evaluation

- With only 13 episodes (9 in the model test period), one episode changes a hit rate by 8 to 11 percentage points.
- No significance tests or confidence intervals were computed, so small differences should not be over-read.
- The network threshold (z = 2) was chosen after looking at the full history.
- The results depend on how a warning is defined (60-day lookback, which start date), as discussed in the Limitations section.
- The November 2026 episode was not yet labeled when the tests were run, so alerts during that month count as false alarms in these tables.

## Supporting files

- Notebooks: `10_evaluation_backtesting.ipynb`, `11_robustness_checks.ipynb`, `14_anomaly_flags_in_models.ipynb`, `14_false_alarms_by_period.ipynb`, `15_alert_lead_time.ipynb`
- Outputs: `notebooks/outputs/salah_week5/walk_forward_comparison.csv`, `notebooks/outputs/salah_week6/`, `notebooks/outputs/rishi_week5/model_metrics.csv`, `notebooks/outputs/rishi_week6/signal_summary.csv`, `notebooks/outputs/rishi_week6/network_vs_vix.csv`
