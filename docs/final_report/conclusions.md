# Conclusions and Future Directions

##### author: Fatima

## 1. Project Overview

The objective of this project was to develop a market stress early-warning system that combines traditional financial indicators, stock network analysis, anomaly detection, volatility forecasting, and natural language processing.

The project investigated whether changes in market structure, financial conditions, and corporate filing sentiment could provide useful warning information before significant market stress periods.

The system was developed using historical U.S. equity market data covering approximately two decades, from 2006 to 2026.

An interactive dashboard was also developed to present financial indicators, network behavior, sentiment trends, anomaly alerts, and volatility forecasts within a unified monitoring environment.

## 2. Key Findings

### 2.1 Traditional Financial Indicators

Traditional indicators, particularly VIX and realized volatility, demonstrated strong performance in identifying existing market stress.

In the initial retrospective classification experiment, the combined financial indicator model achieved a ROC-AUC of 0.9577, compared with 0.9479 for the VIX-only baseline.

The combined model also increased recall from 75.56% to 88.89%.

However, these improvements were accompanied by an increase in false alarms and a reduction in precision.

More realistic walk-forward evaluation and publication-lag adjustments showed that the initial improvements were not consistently maintained.

These findings demonstrate that traditional financial indicators remain important benchmarks and that identifying existing stress is considerably easier than predicting future stress.

### 2.2 Network Analysis and Anomaly Detection

Network analysis demonstrated that relationships between stocks change substantially during periods of financial stress.

Average stock correlations generally increased during major stress periods, indicating stronger co-movement among equities.

Network-based anomaly indicators provided useful information about changes in market structure that may not be fully captured by individual financial indicators.

Under the original stress episode definition, network anomalies successfully warned before eight of the 13 historical stress episodes, with a median lead time of 27.5 days.

Under the trailing volatility definition, network anomalies warned before 12 of the 13 historical episodes, with a median lead time of 24.5 days.

### Historical Network and VIX Comparison

| Metric | Network anomaly | VIX > 25 |
|---|---:|---:|
| Original definition: early warnings | 8/13 | 8/13 |
| Original definition: median lead days | 27.5 | 39.5 |
| Original definition: false alarms/year | 0.62 | 1.37 |
| Trailing definition: early warnings | 12/13 | 13/13 |
| Trailing definition: median lead days | 24.5 | 18.0 |
| Trailing definition: false alarms/year | 0.71 | 1.47 |

Network anomalies generated fewer false alert events than the VIX threshold under both stress definitions.

However, network indicators did not consistently outperform VIX in episode coverage or lead time.

The findings support the use of network analysis as a complementary market monitoring approach rather than a replacement for traditional financial indicators.

### 2.3 Volatility Forecasting

The forecasting component compared persistence, HAR-style volatility forecasting, and models incorporating network cluster features.

| Forecasting approach | Approximate RMSE |
|---|---:|
| Persistence baseline | 0.087 |
| HAR-style model | 0.075 |
| Volatility and cluster features | 0.084 |

The HAR-style model achieved the lowest overall forecasting error and consistently outperformed the persistence baseline across the four evaluated market periods.

Network cluster features improved forecasting performance during certain historical periods but did not consistently outperform the HAR-style model.

These results indicate that the predictive usefulness of network features may depend on the prevailing market regime.

### 2.4 Natural Language Processing and Financial Sentiment

The NLP component successfully expanded from an initial five-company pilot study to a historical sentiment dataset covering 50 companies across all 11 S&P 500 sectors.

The expanded analysis used FinBERT to evaluate sentiment in Management's Discussion and Analysis (MD&A) and Risk Factors sections of SEC filings.

### Expanded NLP Dataset

| Metric | Result |
|---|---:|
| Companies analyzed | 50 |
| Sectors represented | 11 |
| Unique SEC filings | 3,826 |
| Filing-section records | 7,125 |
| Paragraph observations | 446,597 |
| Market-wide daily observations | 5,256 |
| MD&A daily sentiment coverage | 99.70% |
| Risk Factors daily sentiment coverage | 99.54% |

The expanded sentiment analysis confirmed that Risk Factors sections contained considerably more negative financial language than MD&A sections.

At the filing level, average MD&A sentiment was approximately -0.0097, compared with -0.5192 for Risk Factors.

The expanded historical evaluation demonstrated that MD&A tone changes provided early warnings for three of the 13 historical stress episodes.

The median lead time was 40 days under the original stress definition and 50 days under the trailing stress definition.

The MD&A signal generated approximately 0.44 false alert events per year but missed 10 of the 13 historical episodes.

The tested Risk Factors signal did not successfully identify any of the 13 historical episodes.

These findings suggest that financial sentiment can provide additional warning information in selected circumstances but is not sufficiently reliable as a standalone early-warning indicator.

## 3. Overall Predictive Model Performance

The updated predictive model evaluation included 3,591 test days and 180 positive observations.

Four model configurations were compared to determine whether network anomalies and financial sentiment improved early-warning performance.

| Model configuration | ROC-AUC | PR-AUC | Recall | False alarm rate |
|---|---:|---:|---:|---:|
| Baseline: VIX and volatility | 0.6248 | 0.0896 | 0.1833 | 0.0592 |
| Network Z-scores | 0.6015 | 0.0637 | 0.1278 | 0.1023 |
| Network Z-scores and Isolation Forest | 0.4912 | 0.0449 | 0.1833 | 0.1759 |
| Filing sentiment model | 0.5392 | 0.0917 | 0.1222 | 0.0557 |

The baseline achieved the highest ROC-AUC, while the filing sentiment model achieved the highest PR-AUC and lowest false alarm rate.

However, the sentiment model demonstrated lower recall, precision, and ROC-AUC than the baseline.

The addition of network anomaly features also failed to consistently improve predictive performance.

These findings demonstrate that increasing the number of features or model complexity does not necessarily improve early-warning reliability.

Although individual components provide useful market information, their predictive contributions vary across evaluation metrics and historical conditions.

## 4. November 2026 Market Stress Case Study

The November 2026 event study provided a recent example of how the different components of the system behaved during a developing market stress period.

According to the refreshed project dataset, SPY experienced an approximately 11.46% peak-to-low decline between October 6 and November 20, 2026.

VIX reached 35.89 on November 20, while trailing 21-day realized volatility reached approximately 31.30% by November 23.

### Warning Sequence

| Date | Warning signal |
|---|---|
| November 2, 2026 | MD&A sentiment tone-drop warning |
| November 4, 2026 | Network anomaly alarm |
| November 5, 2026 | VIX exceeded 25 |
| November 20, 2026 | Trailing 21-day volatility reached 25% |

The sentiment signal appeared two calendar days before the network anomaly alarm, three calendar days before the VIX warning, and 18 calendar days before the trailing volatility stress threshold was reached.

Average stock correlation also increased from approximately 0.1577 on October 30 to 0.3486 on November 23.

This case study demonstrates how corporate sentiment, network structure, and traditional financial indicators can provide complementary information during developing market stress.

However, the historical evaluation showed that sentiment did not provide early warnings for most previous stress episodes.

Therefore, the November 2026 results should be interpreted as a promising individual case rather than evidence of consistent predictive superiority.

The analysis was performed retrospectively using the refreshed project dataset and does not establish independently verified real-time forecasting performance.

## 5. Practical Contributions

The project produced several practical contributions:

- A unified historical dataset combining financial, network, volatility, and sentiment indicators.
- A stock network analysis framework for monitoring changes in market structure.
- An anomaly detection system for identifying unusual network behavior.
- An expanded FinBERT sentiment pipeline covering 50 companies across all 11 sectors.
- A historical evaluation framework for comparing warning signals and predictive models.
- Robustness experiments across multiple volatility windows and prediction horizons.
- A volatility forecasting framework incorporating traditional and network-based features.
- An interactive dashboard for visualizing market conditions and warning indicators.

The dashboard provides a centralized environment in which users can examine different sources of market stress information rather than relying on a single indicator.

The project also demonstrates the importance of evaluating both predictive performance and practical warning behavior, including lead time, missed episodes, and false alarm frequency.

## 6. Project Limitations

Despite the useful findings, several limitations must be considered.

### 6.1 Predictive Reliability

The early-warning models demonstrated considerably weaker performance than the retrospective stress classification models.

Neither network anomaly features nor corporate filing sentiment consistently improved predictive performance across all evaluation metrics.

### 6.2 Stress Episode Definition

The original stress labels were based on centered realized volatility, which incorporates future returns.

Although this approach is useful for historical analysis, it is not directly observable in real time.

The alternative trailing volatility definition provides a more operationally relevant comparison.

### 6.3 Limited Historical Stress Episodes

The historical warning evaluation included 13 stress episodes, while model-based alert evaluation included nine eligible episodes.

The relatively small number of historical events limits the ability to establish general predictive reliability.

### 6.4 Sentiment Data Availability

SEC filings are released periodically rather than daily.

Although sentiment scores were aligned with trading dates and carried forward, daily observations do not necessarily represent newly available information.

The expanded sentiment dataset also showed lower average company coverage for Risk Factors than for MD&A.

### 6.5 Sentiment Classification Accuracy

FinBERT may misinterpret complex financial language, company-specific terminology, and statements that require additional context.

The initial manual spot check achieved approximately 63% agreement with human-assigned sentiment labels.

### 6.6 Market Regime Dependence

The usefulness of network and sentiment indicators varied across historical market conditions.

Gradually developing financial stress may produce observable warning patterns, while sudden external shocks may occur without substantial advance indications.

### 6.7 Selection and Survivorship Bias

The expanded sentiment analysis focused on a selected group of 50 large companies.

Although this improved sector representation, it may not fully represent historical changes in market composition or the behavior of smaller companies.

### 6.8 Statistical Uncertainty

Formal statistical significance tests and confidence intervals were not established for the reported differences in model performance.

Small improvements, including the increase in sentiment model PR-AUC, should therefore be interpreted cautiously.

### 6.9 Reproducibility and Live Evaluation

The final report incorporates updated team-generated results reviewed on December 2, 2026.

The reported numerical findings were checked against the available project outputs, but the complete refreshed pipeline was not independently rerun during this report update.

Prospective evaluation is still required to establish the reliability of the system under live market conditions.

## 7. Future Directions

Several improvements could strengthen the proposed system.

### 7.1 Expand Financial Sentiment Coverage

Future research could extend the sentiment analysis to a larger and historically representative set of S&P 500 companies.

Additional financial text sources, such as earnings call transcripts, financial news, and corporate announcements, could provide more frequent sentiment updates.

### 7.2 Improve Sentiment Classification

Additional manually labeled financial text could be used to evaluate and improve sentiment classification accuracy.

Future experiments could investigate whether alternative financial language models or domain-specific fine-tuning improve the identification of meaningful changes in corporate tone.

### 7.3 Improve Alert Calibration

Future work could investigate alternative anomaly thresholds, adaptive warning rules, and methods for combining multiple warning signals.

Alert thresholds should be evaluated using historical training and validation data before being applied to unseen test periods.

The objective should be to balance early-warning sensitivity against excessive false alarms.

### 7.4 Strengthen Temporal Evaluation

Additional evaluation should use strictly chronological training and testing procedures, publication-lag adjustments, and point-in-time data availability.

Prospective testing would provide a more realistic assessment of how the system performs when future market information is unavailable.

### 7.5 Investigate Market Regime Dependence

Future models could incorporate market regime information to determine when network features, sentiment indicators, or traditional financial indicators are most informative.

This may help improve the interpretation of warning signals across different economic and financial conditions.

### 7.6 Improve Statistical Evaluation

Future research should establish confidence intervals and statistical significance tests for differences in model performance.

Additional stress episodes and longer prospective evaluation periods would also help determine whether observed improvements are consistent.

### 7.7 Enhance Dashboard Functionality

The dashboard could be further improved through automated data updates, configurable warning thresholds, historical alert explanations, and additional sentiment visualizations.

These improvements could make the system more useful for ongoing market monitoring and research.

## 8. Final Conclusion

This project demonstrates that traditional financial indicators, stock network analysis, volatility forecasting, and financial sentiment can be integrated into a unified market stress monitoring framework.

The results show that traditional indicators remain strong benchmarks for identifying financial stress.

Network anomaly signals provided useful historical warning information and generated fewer false alert events than a simple VIX threshold, although their predictive advantages were not consistent across all experiments.

The expanded NLP component successfully processed 446,597 paragraph observations across 3,826 SEC filings from 50 companies, providing nearly continuous market-wide sentiment coverage.

Corporate filing sentiment demonstrated potential as a complementary warning indicator, particularly during the November 2026 case study. However, its limited historical episode coverage and mixed predictive model performance highlight the need for further evaluation.

The forecasting analysis also demonstrated that simpler volatility models can outperform more complex approaches, emphasizing the importance of strong baseline comparisons.

Overall, the project does not establish a consistently reliable method for predicting financial crises. Instead, it demonstrates the value of combining multiple sources of information to improve market awareness, identify unusual behavior, and support the interpretation of developing financial stress.

The proposed system is therefore best viewed as a supplementary market monitoring and decision-support framework rather than a standalone financial crisis prediction system.

With further improvements in data coverage, alert calibration, statistical evaluation, and prospective testing, the framework provides a useful foundation for continued research into financial market early-warning systems.