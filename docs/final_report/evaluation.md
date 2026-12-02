# Model Evaluation, Backtesting, and Robustness Analysis

##### author: Fatima

## 1. Evaluation Objectives

The objective of the evaluation phase was to determine whether combining traditional financial indicators, network-based features, anomaly detection, and financial sentiment could improve the identification and early prediction of market stress.

The evaluation focused on the following research questions:

- Can combined financial indicators outperform a VIX-only baseline?
- Do network-based anomaly features improve early-warning performance?
- Can corporate filing sentiment provide additional predictive information?
- How sensitive are the results to different volatility windows and prediction horizons?
- Can the system identify market stress before conventional indicators reach their warning thresholds?
- Do the results remain consistent under more realistic walk-forward evaluation conditions?

Multiple experiments were conducted throughout the project to investigate these questions.

## 2. Evaluation Metrics

The following metrics were used to evaluate classification and early-warning performance:

| Metric | Description |
|---|---|
| Accuracy | Proportion of correctly classified observations |
| Precision | Proportion of predicted stress observations that were actual stress observations |
| Recall | Proportion of actual stress observations successfully identified |
| F1-score | Harmonic mean of precision and recall |
| ROC-AUC | Ability to distinguish stress from non-stress observations |
| PR-AUC | Precision-recall performance, particularly useful for imbalanced datasets |
| False alarm rate | Proportion of non-stress observations incorrectly flagged |
| Lead time | Number of days between an early warning and the defined stress episode onset |
| False alarms per year | Frequency of false alert events relative to the evaluation period |

Market stress events are relatively rare compared with normal market conditions. Therefore, accuracy alone was not considered sufficient to evaluate model performance.

Particular attention was given to recall, PR-AUC, lead time, and false alarm frequency.

## 3. Initial Baseline and Combined Model Evaluation

The initial evaluation compared a VIX-only baseline against a combined model incorporating multiple financial indicators.

### Initial Classification Results

| Metric | VIX-only baseline | Combined model |
|---|---:|---:|
| Accuracy | 0.9196 | 0.8876 |
| Precision | 0.5075 | 0.4145 |
| Recall | 0.7556 | 0.8889 |
| F1-score | 0.6071 | 0.5654 |
| ROC-AUC | 0.9479 | 0.9577 |
| PR-AUC | 0.7241 | 0.7506 |
| False alarm rate | 0.0657 | 0.1125 |

The combined model achieved higher recall, ROC-AUC, and PR-AUC than the VIX-only baseline.

Recall increased from approximately 75.56% to 88.89%, indicating that the combined model identified more stress observations.

However, the combined model also produced more false alarms and achieved lower precision, accuracy, and F1-score.

These results demonstrated an important trade-off between identifying more stress observations and maintaining reliable warning signals.

The initial experiment primarily evaluated retrospective stress classification rather than strictly prospective early-warning prediction.

## 4. Initial Sentiment Feature Evaluation

The original sentiment dataset covered five major technology companies during 2022.

Daily sentiment features were merged with traditional financial indicators to investigate whether corporate filing sentiment could improve classification performance.

The merged dataset contained:

| Dataset component | Observations |
|---|---:|
| Complete observations | 172 |
| Training observations | 137 |
| Testing observations | 35 |

The initial experiment suggested modest improvements in recall and PR-AUC when sentiment features were included.

However, the small testing dataset, limited company coverage, and concentration within the technology sector prevented strong conclusions regarding general predictive performance.

This experiment served as a preliminary feasibility assessment before the sentiment pipeline was expanded to 50 companies.

## 5. Robustness Analysis

Robustness checks were conducted to investigate whether model performance depended heavily on the selected volatility window or prediction horizon.

### Volatility Window Sensitivity

Three volatility windows were evaluated:

- 10 trading days
- 21 trading days
- 42 trading days

Stress labels showed approximately 95% agreement across the tested window configurations.

The combined model generally achieved higher recall, F1-score, and PR-AUC than the VIX-only baseline across the tested windows.

### Selected Results: 21-Day Volatility Window

| Metric | VIX-only baseline | Combined model |
|---|---:|---:|
| Recall | 0.8125 | 0.8906 |
| F1-score | 0.6209 | 0.6404 |
| ROC-AUC | 0.9451 | 0.9615 |
| PR-AUC | 0.6953 | 0.7590 |
| False alarm rate | 0.0846 | 0.0936 |

The combined model demonstrated improved classification performance under the 21-day volatility configuration, although the false alarm rate also increased.

The robustness experiments used threshold-based proxy stress labels rather than the original episode-adjusted stress labels. Consequently, their results should be interpreted separately from the main historical episode evaluation.

### Prediction Horizon Sensitivity

Additional experiments evaluated shifted stress targets at prediction horizons of:

- 1 trading day
- 5 trading days
- 10 trading days

The combined model generally maintained higher recall and PR-AUC across the tested horizons.

However, at the five-day and ten-day horizons, the combined model achieved lower F1-scores and generated more false alarms than the baseline.

These findings suggest that adding financial indicators can improve stress sensitivity without necessarily improving the overall reliability of longer-horizon warnings.

## 6. Walk-Forward Evaluation

A more realistic evaluation was conducted using chronological walk-forward testing and publication-lag adjustments for financial indicators.

Unlike conventional random train-test splitting, walk-forward evaluation preserves the temporal ordering of financial observations.

### Walk-Forward Comparison

| Evaluation setup | Model | ROC-AUC | PR-AUC |
|---|---|---:|---:|
| Initial evaluation | VIX only | 0.9479 | 0.7241 |
| Initial evaluation | Combined | 0.9577 | 0.7506 |
| Publication-lag adjustment | VIX only | 0.9479 | 0.7241 |
| Publication-lag adjustment | Combined | 0.9512 | 0.7206 |
| Walk-forward classification | VIX only | 0.9434 | 0.7607 |
| Walk-forward classification | Combined | 0.9180 | 0.7112 |
| Walk-forward early warning | VIX only | 0.5711 | 0.0677 |
| Walk-forward early warning | Combined | 0.4902 | 0.0662 |

The initial improvements observed in the combined model were not consistently maintained after publication-lag adjustments and walk-forward testing.

Under the walk-forward early-warning configuration, both models demonstrated substantially weaker performance than the retrospective classification experiments.

The combined model achieved a ROC-AUC of approximately 0.49, indicating discrimination performance close to random ranking.

These findings highlight the difference between identifying existing market stress and predicting future market stress.

## 7. Updated Network Anomaly and Sentiment Model Evaluation

Following the November 2026 data refresh, the predictive evaluation was expanded to include updated network anomaly features and corporate filing sentiment.

The updated results were reviewed on December 2, 2026.

### Evaluation Dataset

| Metric | Result |
|---|---:|
| Test days | 3,591 |
| Positive observations | 180 |
| Positive class prevalence | 5.01% |

Four model configurations were evaluated:

- Baseline using VIX and volatility.
- Model incorporating network Z-score features.
- Model incorporating network Z-scores and Isolation Forest features.
- Model incorporating filing sentiment features.

### Updated Model Performance

| Metric | Baseline | + Z-scores | + Z-scores and IF | + Filing sentiment |
|---|---:|---:|---:|---:|
| ROC-AUC | 0.6248 | 0.6015 | 0.4912 | 0.5392 |
| PR-AUC | 0.0896 | 0.0637 | 0.0449 | 0.0917 |
| Precision | 0.1404 | 0.0618 | 0.0521 | 0.1038 |
| Recall | 0.1833 | 0.1278 | 0.1833 | 0.1222 |
| False alarm rate | 0.0592 | 0.1023 | 0.1759 | 0.0557 |

### Network Anomaly Findings

Adding network Z-score features reduced ROC-AUC and PR-AUC relative to the baseline.

The model incorporating both Z-scores and Isolation Forest features achieved a ROC-AUC of approximately 0.49 and generated the highest false alarm rate among the four configurations.

These findings indicate that increasing model complexity did not necessarily improve predictive performance.

Network features may remain useful for monitoring structural changes in financial markets even when their inclusion does not improve classification models.

### Expanded Sentiment Findings

The filing sentiment model achieved the highest PR-AUC and lowest false alarm rate among the evaluated configurations.

Compared with the baseline:

- PR-AUC increased from 0.0896 to 0.0917.
- False alarm rate decreased from 5.92% to 5.57%.
- ROC-AUC decreased from 0.6248 to 0.5392.
- Precision decreased from 14.04% to 10.38%.
- Recall decreased from 18.33% to 12.22%.

The sentiment model therefore demonstrated mixed performance.

Although the model produced fewer false alarms and a modest improvement in PR-AUC, it identified fewer actual stress observations and demonstrated weaker overall discrimination.

No statistical significance testing was performed to establish whether the small PR-AUC improvement was meaningful.

## 8. Historical Early-Warning and Lead-Time Evaluation

Historical early-warning evaluation was conducted across 13 market stress episodes.

The evaluation compared network anomalies, conventional financial indicators, and expanded filing sentiment signals.

An early warning was defined using the project's warning window of up to 60 trading days before the stress episode onset. Late warnings were evaluated within the specified post-onset window.

Two stress episode definitions were considered:

- The original episode start definition based on centered volatility.
- The alternative trailing volatility episode start definition.

The trailing definition provides a more operationally relevant comparison because trailing volatility does not require future returns to calculate the current volatility measurement.

### Original Stress Episode Definition

| Signal | Episodes | Early | Late | Missed | Median lead days | False alarms/year |
|---|---:|---:|---:|---:|---:|---:|
| Network anomaly | 13 | 8 | 4 | 1 | 27.5 | 0.62 |
| Network Z-score only | 13 | 8 | 4 | 1 | 27.5 | 0.62 |
| VIX > 25 | 13 | 8 | 5 | 0 | 39.5 | 1.37 |
| VIX Z-score >= 2 | 13 | 7 | 5 | 1 | 29.0 | 1.28 |
| STLFSI4 > 0 (lagged) | 13 | 8 | 3 | 2 | 41.5 | 1.14 |
| STLFSI4 > 1 (lagged) | 13 | 2 | 0 | 11 | 57.5 | 0.24 |
| MD&A tone drop | 13 | 3 | 0 | 10 | 40.0 | 0.44 |
| Risk Factors signal | 13 | 0 | 0 | 13 | N/A | 0.39 |

Under the original stress episode definition, network anomalies and VIX above 25 both successfully warned before eight historical episodes.

The network anomaly signal generated approximately 0.62 false alert events per year, compared with approximately 1.37 for VIX above 25.

However, VIX achieved a longer median lead time and missed no episodes when late warnings were also considered.

### Trailing Stress Episode Definition

| Signal | Episodes | Early | Late | Missed | Median lead days | False alarms/year |
|---|---:|---:|---:|---:|---:|---:|
| Network anomaly | 13 | 12 | 0 | 1 | 24.5 | 0.71 |
| Network Z-score only | 13 | 12 | 0 | 1 | 24.5 | 0.71 |
| VIX > 25 | 13 | 13 | 0 | 0 | 18.0 | 1.47 |
| VIX Z-score >= 2 | 13 | 11 | 1 | 1 | 23.0 | 1.33 |
| STLFSI4 > 0 (lagged) | 13 | 10 | 3 | 0 | 35