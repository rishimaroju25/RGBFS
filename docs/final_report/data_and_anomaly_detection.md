# Data Pipeline, Network Anomaly Detection, and Alert Lead Time

**Author:** Rishi

This section covers three pieces of the project: the stock data everything else is built on, the anomaly detector that watches how tightly stocks move together, and the test we used to score every warning signal on how early it fired. Every number below comes from a file in the repository, and the file is named next to the result.

## 1. Data

### 1.1 Which stocks, and why it matters

A common shortcut is to download today's S&P 500 list and pull 20 years of prices for those 500 companies. That quietly removes every company that went bankrupt, got acquired, or was dropped from the index, so the past looks calmer and more profitable than it really was. This is called survivorship bias.

To avoid it, we used a point-in-time membership list (the public `fja05680/sp500` dataset), which records which companies were in the index on each date. From 2005 to November 2026, 977 different tickers were members at some point. On any given day, a stock only counts if it was in the index that day.

Prices come from Yahoo Finance through the `yfinance` package. Yahoo has a known gap: when a company is acquired or delisted, its price history often disappears. Of the 977 members, 342 have no Yahoo prices for the time they were in the index, and overall 77.1% of member-days have a price. Coverage is about 62% in 2008 and about 92% in 2022, because older periods include more companies that no longer exist (`docs/survivorship_bias.md`). We did not fix this, since the clean alternative (CRSP) needs a paid subscription. Instead we report it as a limitation: in 2008 the stocks we are missing are mostly the ones that failed, so our network measures probably understate how bad 2008 was.

Market-level data (the S&P 500 index `^GSPC`, SPY, the VIX, and the St. Louis Fed Financial Stress Index STLFSI4) comes from Yahoo and FRED. The full date conventions and column definitions are in `docs/universe_and_dates.md` and `docs/data_dictionary.md`.

### 1.2 Cleaning the returns

Raw prices have errors, so `src/returns.py` turns them into one shared table of daily returns that every other part of the project starts from. The rules are:

- **Stale prices:** five or more identical closes in a row usually means Yahoo kept repeating a dead quote. These days are removed (1,770 returns).
- **Spikes:** a one-day move of more than 40% that goes back to within 10% of the old price the next day is treated as a data error and removed (12 returns). We originally used a three-day window, but that deleted real moves such as AIG in September 2008, so we shortened it to one day.
- **Large moves kept:** a move above 40% that does not reverse is treated as real and kept (66 returns), for example the Fannie Mae and Freddie Mac drops in September 2008.
- **Manual overrides:** a short list in `docs/return_overrides.csv` (11 rows) drops or keeps specific ticker ranges after a hand check, mostly reused ticker symbols.

Counts are from `data/processed/returns_summary.csv`. In total, 2,119,862 member-days have a usable return, and 631 tickers have at least one. As a sanity check, an equal-weighted average of our cleaned returns has a 0.964 correlation with the S&P 500 index over the full period (notebook `04_returns_and_windows.ipynb`).

### 1.3 Stress labels

To score any warning system, we first need to say when stress actually happened. Salah wrote the labeling rule (`docs/stress_label_rule.md`). A day counts as stressed when the S&P 500's 21-day realized volatility, centered on that day, is at least 25% (annualized). Nearby stress days are merged into one episode if they are less than 20 trading days apart, and episodes shorter than 10 days are dropped. This gives 13 episodes covering 11.5% of trading days. The 25% cutoff is about twice the median volatility (12.9%) and close to the 90th percentile (26.5%).

The centered window uses 10 days of future returns, so it is only used as an answer key, never as a model input. For each episode we report two start dates: `start`, from the centered window, and `start_trailing`, the first day the ordinary backward-looking 21-day volatility reaches 25%, which is something you could actually see in real time. As a check that the labels capture real stress, the VIX averages 35.6 inside episodes and 17.0 outside, and STLFSI4 averages 1.84 inside and -0.28 outside.

## 2. Measuring how connected the market is

The idea behind the network part of the project is that in a crisis, stocks stop moving independently and start moving together. We measure that with `src/windows.py`, using trailing 60-trading-day windows recalculated every 5 trading days. Each window only uses stocks with a return on every day, and a value dated *t* only uses data up to *t*. There is a test in `tests/` that changes future returns and checks that past values do not change.

For each window we compute:

- **Average correlation:** the mean pairwise correlation between all stocks in the window.
- **PC1 share:** the share of total variance explained by the first principal component, which is basically "the market factor."
- **Absorption ratio:** the share of variance explained by the top fifth of principal components (Kritzman et al., 2011). A higher value means a few common forces drive most of the market.

The final file (`connectedness_60d.parquet`) has 1,089 windows from April 2005 to November 2026, with 263 to 500 stocks per window (median 375). Average correlation ranges from 0.07 to 0.72 with a mean of 0.32. Inside stress episodes it averages 0.52, compared with 0.30 outside. Absorption averages 0.80 inside episodes and 0.67 outside.

**A bug we found and fixed.** Our first version of the absorption ratio always used 10 components. With 60 days of data and several hundred stocks, the correlation matrix only has about 59 nonzero eigenvalues, so 10 components already explained most of the variance and the absorption ratio barely moved; it sat near the top of its range almost all the time. We changed it to use one fifth of the window's rank (about 12 components), which follows the spirit of the original paper, where the number of components is a fixed fraction of the number of assets. After the fix, absorption ranges from 0.53 to 0.93 and rises clearly in 2008, 2011, and 2020. (Fatima's separate 252-day version in notebook `09_absorption_ratio.ipynb` uses 10 components on a longer window, where that problem is much smaller.)

## 3. Anomaly detection

### 3.1 Method

The detector (`src/anomaly.py`, notebook `13_anomaly_detection.ipynb`) asks one question every week: is the market more connected than it has been over the past year? It has two parts.

**Z-scores.** For each measure (average correlation, PC1 share, absorption, Brandon's network density, and the 20-day change in average correlation and in absorption), we compute a z-score against the previous 52 windows, which is about one year. The current value is not included in its own baseline. A z-score needs at least 26 windows of history. The z-score part fires when any measure is at least 2 standard deviations above its trailing mean.

**Isolation Forest.** An Isolation Forest (Liu, Ting & Zhou, 2008) looks at all the measures at once and flags unusual combinations. We fit it walk-forward: the first fit uses about three years of data, and it is refit once a year using only past data. A window is flagged when its anomaly score is above the 95th percentile of the scores in its training data. Because Isolation Forest also flags unusually *calm* markets, we only keep a flag when the average z-score points toward stress.

The final alert fires when either part fires.

### 3.2 Choosing the threshold

We tested z-thresholds of 1.5, 2, and 2.5 and Isolation Forest cutoffs at the 90th, 95th, and 99th percentiles (`notebooks/outputs/rishi_week4/threshold_sensitivity.csv`):

| Z threshold | Warned early | Late | Missed | False alarms per year |
|---|---:|---:|---:|---:|
| 1.5 | 10 | 3 | 0 | 0.90 |
| 2.0 | 8 | 4 | 1 | 0.62 |
| 2.5 | 5 | 4 to 5 | 3 to 4 | 0.47 |

A lower threshold catches more episodes but also fires more often in calm markets. We kept z = 2 because it is a standard cutoff and sits in the middle of the trade-off. To be honest about this, we did look at the full history when making that choice, so the threshold was not picked blind.

The Isolation Forest cutoff made no difference at z = 2 and only a small difference at z = 2.5. In practice, the Isolation Forest added nothing: the combined alert is the same as the z-score alert on its own. We kept it in the code because it is cheap, but the results below are really the results of the z-score detector.

### 3.3 What the detector sees

The alert is on for 11.8% of days. On a day-by-day basis, 11.3% of alert days fall within the 20 trading days before an episode starts, compared with a base rate of about 5%, so alerts are roughly twice as likely as a random day to come shortly before stress. That is a real signal, but most alert days are still not followed by an episode. Figure: `notebooks/outputs/rishi_week4/anomaly_timeline.png`.

## 4. Scoring warnings by lead time

### 4.1 The rules

We wanted one fair test that every signal in the project could go through, so `src/alerts.py` and notebook `15_alert_lead_time.ipynb` score them all the same way:

- **Early:** the signal's first alert falls within the 60 trading days before an episode starts. The lead time is the number of trading days between that alert and the start.
- **Late:** the first alert comes within 10 trading days after the start.
- **Missed:** no alert in that whole window.
- **False alarm:** an alert event (flagged days less than 5 quiet days apart are merged into one event) that is not followed by an episode start within 60 trading days. We report these per year so that signals that fire constantly cannot look good just by being on all the time.

The comparison signals are VIX above 25, a VIX z-score of at least 2, STLFSI4 above 0 and above 1, an MD&A tone drop (z of -2 or lower), and Risk Factors turning negative (z of 2 or higher). STLFSI4 is delayed 4 trading days because it is published about a week after the period it describes. The results below use data through November 23, 2026.

### 4.2 Results

Using the `start` date (`notebooks/outputs/rishi_week6/signal_summary.csv`):

| Signal | Early | Late | Missed | Median lead (days) | False alarms per year |
|---|---:|---:|---:|---:|---:|
| Network anomaly | 8 | 4 | 1 | 27.5 | 0.62 |
| VIX > 25 | 8 | 5 | 0 | 39.5 | 1.37 |
| VIX z ≥ 2 | 7 | 5 | 1 | 29.0 | 1.28 |
| STLFSI4 > 0 | 8 | 3 | 2 | 41.5 | 1.14 |
| STLFSI4 > 1 | 2 | 0 | 11 | 57.5 | 0.24 |
| MD&A tone drop | 3 | 0 | 10 | 40.0 | 0.44 |
| Risk Factors negative | 0 | 0 | 13 | n/a | 0.39 |

Using `start_trailing`, which is usually later, more warnings count as early. The network signal goes to 12 early, 0 late, and 1 missed, with a median lead of 24.5 days and 0.71 false alarms per year, and VIX > 25 warns early for all 13 with a median lead of 18 days and 1.47 false alarms per year. We think the `start` results are the fairer ones, because the trailing start comes after stress has already begun, so some "early" warnings under it arrived when the market was already falling.

The network signal was early for August 2007 (6 days), Lehman in 2008 (22), the 2011 debt ceiling crisis (7), the Q4 2018 selloff (30), Russia's invasion of Ukraine (51), both 2022 rate-hike legs (25 and 56 days; the alert for the second leg was already on when the window opened), and the 2025 tariff selloff (51). It was late for the 2010 flash crash, the 2015 China devaluation, February 2018, and COVID-19, by 1 to 9 trading days each, and it missed Bear Stearns (`lead_times_by_episode_start.csv`, Figure `notebooks/outputs/rishi_week6/alert_timeline.png`).

### 4.3 Network vs. VIX, episode by episode

Counting episodes is not the full picture, so we compared the network signal's first alert with the VIX's first alert for each episode (`network_vs_vix.csv`, `start` dates):

- Against VIX > 25, the network signal was earlier for 4 episodes (August 2007, 2011, February 2018 by one day, and 2025 by 43 days), tied on 1, and later on 8.
- Against a VIX z-score of at least 2, it was earlier for 3 (Lehman by 32 days, 2011 by 15, and the second 2022 leg), tied on 1, and later on 9.

So the network signal is usually *not* faster than the VIX. Its main advantage is that it fires less often when nothing happens: 0.62 false alarms per year versus 1.37 for VIX > 25. The pattern also makes sense: crises that build over weeks (2007, Lehman, 2011, 2022, 2025) show up in correlations ahead of time, while sudden shocks (flash crash, February 2018, COVID-19) do not, because a 60-day window needs time to react.

## 5. Adding the anomaly flags to a model

We also tested whether the anomaly features help a simple prediction model (notebook `14_anomaly_flags_in_models.ipynb`). The target on each day is "will a stress episode start in the next 20 trading days?" Days already inside an episode are left out, since the question is early warning, not recognizing a crisis that is already happening. We used logistic regression, trained walk-forward with a yearly refit and a 20-day gap between training and test data so that no training target overlaps the test period. An alert fires when the predicted probability is above the 90th percentile of the training-period probabilities. The test set has 3,591 days, 180 of them positive (5.0%), covering 9 episodes.

| Model | ROC-AUC | PR-AUC | Precision | Recall | Early warnings (of 9) | False alarms per year |
|---|---:|---:|---:|---:|---:|---:|
| VIX + volatility (baseline) | 0.625 | 0.090 | 0.140 | 0.183 | 5 | 1.0 |
| + network z-scores | 0.602 | 0.064 | 0.062 | 0.128 | 4 | 2.2 |
| + z-scores + Isolation Forest | 0.491 | 0.045 | 0.052 | 0.183 | 5 | 2.0 |
| + filing sentiment | 0.539 | 0.092 | 0.104 | 0.122 | 3 | 0.9 |

(`notebooks/outputs/rishi_week5/model_metrics.csv` and `model_lead_summary.csv`.) Adding the network features made the model worse. All four models are only a little better than guessing at predicting an episode start 20 days ahead, which matches what Salah found with his walk-forward comparison (ROC-AUC 0.57 for VIX alone in the early-warning setup). Our reading is that the network anomaly works better as a standalone alarm with its own threshold than as an extra column in a linear model, where its rare spikes get washed out by the many ordinary days.

## 6. November 2026

The most recent selloff gave us a live example (`scripts/nov2026_event_study.py`, `notebooks/outputs/rishi_week8/summary.json`). SPY fell 11.46% from its October 6 high to its November 20 low, including 8.9% from November 13 to 20, and then rose 4.6% on November 23. The VIX closed at 35.89 on November 20. Average stock correlation in the 60-day window rose from 0.158 on October 30 to 0.349 on November 23.

The order of the signals was: MD&A tone drop on November 2, network anomaly on November 4, VIX above 25 on November 5, and trailing 21-day volatility reaching 25% on November 20 (it was 31.3% on November 23). So the network alarm came 12 trading days before trailing volatility crossed 25%, but only one day before the VIX did. Because the centered label needs 10 future trading days, this episode was not yet labeled when we ran the test, so in the tables above the November alerts still count as false alarms. One case is encouraging but is not evidence on its own.

## 7. Limitations of this part

- **Survivorship gaps:** about 23% of member-days have no price, mostly in early years and among failed firms.
- **Few episodes:** with 13 episodes, one episode changes a hit rate by about 8 percentage points, and none of our differences has been tested for statistical significance.
- **Threshold choice:** z = 2 was chosen after seeing the full history, so the lead-time results are somewhat optimistic.
- **Isolation Forest:** it added nothing, so the "two detectors" are really one.
- **Slow window:** a 60-day window reacts slowly to sudden shocks and stays high for months after one, which is why the network signal was late for the flash crash, February 2018, and COVID-19.
- **Revised data:** FRED gives today's revised history of STLFSI4, not the values that were published at the time.

## 8. Supporting files

- Code: `src/returns.py`, `src/windows.py`, `src/anomaly.py`, `src/alerts.py`, `scripts/nov2026_event_study.py`, tests in `tests/`
- Notebooks: `04_returns_and_windows.ipynb`, `13_anomaly_detection.ipynb`, `13_lookahead_check.ipynb`, `14_anomaly_flags_in_models.ipynb`, `15_alert_lead_time.ipynb`
- Outputs: `notebooks/outputs/rishi_week4/`, `rishi_week5/`, `rishi_week6/`, `rishi_week8/`
- Documentation: `docs/universe_and_dates.md`, `docs/survivorship_bias.md`, `docs/stress_label_rule.md`, `docs/lookahead_checklist.md`, `docs/data_dictionary.md`

## References

Kritzman, M., Li, Y., Page, S., & Rigobon, R. (2011). Principal components as a measure of systemic risk. *The Journal of Portfolio Management, 37*(4), 112-126.

Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. In *Proceedings of the 2008 IEEE International Conference on Data Mining* (pp. 413-422).

fja05680. (n.d.). *sp500: S&P 500 historical components* [Data set]. GitHub. https://github.com/fja05680/sp500
