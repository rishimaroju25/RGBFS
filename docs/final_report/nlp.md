# Natural Language Processing (NLP) and Sentiment Analysis

**Author:** Fatima 

## 1. Data Collection and Preprocessing

The NLP component of our Market Stress Early-Warning System uses financial disclosures from SEC EDGAR to investigate whether changes in corporate sentiment can provide early indications of market stress.

The initial prototype focused on five companies: Apple, Amazon, Alphabet, Microsoft, and NVIDIA during 2022. The analysis was subsequently expanded to 50 S&P 500 companies across all 11 sectors, covering 2006 to 2026.

We focused on two sections of annual 10-K and quarterly 10-Q filings:

- Management's Discussion and Analysis (MD&A)
- Risk Factors

Paragraphs containing fewer than 15 words were excluded. Repeated Risk Factors paragraphs were removed using a 90% text similarity threshold. The expanded pipeline compares paragraphs with the company's previous four filings to reduce repetitive information and focus on new disclosures.

## 2. FinBERT Sentiment Analysis

We used FinBERT, a pre-trained language model designed for financial text, to classify each retained paragraph into three sentiment categories:

- Positive: +1
- Neutral: 0
- Negative: -1

Paragraph scores were aggregated by company, filing, and section to calculate average sentiment and the proportion of negative paragraphs.

Tone change was calculated by comparing average sentiment with the previous filing of the same company, section, and filing type.

The expanded pipeline also uses a reusable sentiment scoring cache to improve processing efficiency and avoid repeatedly scoring identical text.

## 3. Daily Sentiment Features

Filing dates were aligned with trading days, and sentiment features were carried forward until the next applicable filing. An additional one-trading-day delay was applied to reduce look-ahead bias.

Market-wide sentiment indicators were calculated by averaging available company-level features. Filing information older than 130 trading days was excluded from the market-wide calculations.

These features allow corporate sentiment information to be combined with traditional financial indicators, network features, and volatility measurements.

## 4. Initial Sentiment Analysis Results

The initial five-company sentiment dataset produced the following results:

| Metric | Result |
|---|---:|
| Companies analyzed | 5 |
| Trading days | 251 |
| Filing sections | 2 |
| Total daily records | 2,510 |
| Available sentiment scores | 2,052 |
| Missing sentiment scores | 458 |
| Sentiment data coverage | 81.8% |
| Unique filing-section observations | 37 |
| Available filing-to-filing sentiment changes | 27 |

A manual sentiment spot check showed that FinBERT classified 19 out of 25 Risk Factors paragraphs as negative, compared with only 2 out of 25 MD&A paragraphs.

FinBERT achieved approximately 63% agreement with manually assigned sentiment labels.

These preliminary findings indicated that Risk Factors contained more negative financial language than MD&A sections.

## 5. Initial Sentiment Anomaly Detection

Sentiment anomaly detection was performed using modified Z-scores to identify unusual changes in corporate filing tone.

Separate baselines were used for MD&A and Risk Factors because their sentiment distributions and variability differed.

A primary absolute modified Z-score threshold of 3.5 was selected.

Of the 37 unique filing-section observations, 27 contained usable sentiment changes. No observations exceeded the primary anomaly threshold.

The largest absolute modified Z-score was observed for NVIDIA's MD&A on August 31, 2022, with a score of approximately -3.29 and a sentiment change of -0.2576.

### Threshold Sensitivity

| Modified Z-score threshold | Detected anomalies |
|---|---:|
| 1.5 | 4 |
| 2.0 | 2 |
| 2.5 | 1 |
| 3.0 | 1 |
| 3.5 | 0 |
| 4.0 | 0 |

Lower thresholds identified more potential anomalies. However, without ground-truth sentiment anomaly labels, these additional flags could not be confirmed as accurate early-warning signals.

The threshold of 3.5 was retained as the primary rule for the initial experiment.

## 6. Cluster-Level Sentiment Aggregation

To integrate NLP features with network analysis, sentiment data was merged with network community assignments using trading dates and stock tickers.

The initial analysis loaded 2,510 sentiment records and 95,601 cluster records. Sentiment scores were aggregated by date and community to calculate mean sentiment and paragraph counts at the cluster level.

Selected results included:

| Date | Cluster ID | Mean sentiment |
|---|---:|---:|
| January 31, 2022 | 2 | -0.1378 |
| March 1, 2022 | 1 | -0.1870 |
| March 29, 2022 | 1 | -0.2164 |
| April 27, 2022 | 1 | -0.2395 |
| May 25, 2022 | 1 | -0.3475 |

The observations assigned to cluster 1 showed increasingly negative mean sentiment between March and May 2022. However, changes in community membership may also have influenced these results.

This approach demonstrated how company-level financial sentiment could be integrated with network-based features.

## 7. Expanded Sentiment Dataset

The original FinBERT methodology was successfully expanded to 50 S&P 500 companies across all 11 sectors.

The expanded sentiment scoring results were available following the November 2026 data refresh and were reviewed on December 2, 2026.

### Dataset Summary

| Metric | Result |
|---|---:|
| Companies analyzed | 50 |
| Sectors represented | 11 |
| First filing date | January 25, 2006 |
| Last filing date | November 20, 2026 |
| Unique SEC filings | 3,826 |
| Filing-section records | 7,125 |
| Total paragraph observations | 446,597 |
| MD&A filing-section records | 3,784 |
| Risk Factors filing-section records | 3,341 |
| Market-wide daily records | 5,256 |
| Market-wide sentiment features | 8 |

The paragraph total represents the sum of paragraph counts across filing-section records rather than the number of distinct text passages.

The expanded dataset provides substantially broader historical and sector coverage than the original five-company pilot.

## 8. Expanded Filing-Level Sentiment Results

The expanded analysis produced the following filing-level summary statistics:

| Metric | MD&A | Risk Factors |
|---|---:|---:|
| Filing-section records | 3,784 | 3,341 |
| Average sentiment | -0.009659 | -0.519229 |
| Mean negative paragraph share | 21.91% | 54.60% |
| Average tone change | 0.000478 | 0.011557 |

MD&A sentiment remained close to neutral on average, while Risk Factors contained considerably more negative financial language.

The mean negative paragraph share in Risk Factors was approximately 2.5 times that of MD&A.

These findings support the descriptive pattern observed in the original pilot study. However, negative sentiment alone does not necessarily indicate an upcoming financial crisis.

## 9. Market-Wide Daily Sentiment Results

The expanded market-wide dataset covers January 3, 2006, through November 23, 2026, and contains 5,256 daily observations.

### Data Coverage

| Feature | Available records | Coverage |
|---|---:|---:|
| MD&A sentiment | 5,240 | 99.70% |
| MD&A tone change | 5,182 | 98.59% |
| MD&A negative share | 5,240 | 99.70% |
| MD&A company count | 5,240 | 99.70% |
| Risk Factors sentiment | 5,232 | 99.54% |
| Risk Factors tone change | 5,168 | 98.33% |
| Risk Factors negative share | 5,232 | 99.54% |
| Risk Factors company count | 5,232 | 99.54% |

### Market-Wide Summary Statistics

| Metric | MD&A | Risk Factors |
|---|---:|---:|
| Average daily sentiment | -0.0120 | -0.5066 |
| Average daily tone change | 0.0013 | 0.0049 |
| Mean negative paragraph share | 22.31% | 53.38% |
| Sentiment standard deviation | 0.0526 | 0.0927 |
| Tone-change standard deviation | 0.0308 | 0.1372 |
| Average daily company coverage | 45.93 | 22.37 |

The expanded dataset achieved nearly continuous market-wide sentiment coverage.

Risk Factors sentiment was more negative and more variable than MD&A sentiment. However, Risk Factors also had lower average daily company coverage.

High daily coverage does not imply that new financial disclosures were released every day, since sentiment values were carried forward between filings.

## 10. Expanded Sentiment Early-Warning Evaluation

The expanded sentiment features were evaluated across 13 historical market stress episodes.

The market-wide sentiment anomaly analysis used a rolling 252-trading-day historical baseline, a minimum of 120 observations, and a one-day shift in the historical baseline.

The evaluated sentiment signals included:

- MD&A tone drop with a Z-score of -2 or lower.
- Risk Factors negative-turn signal with a Z-score threshold of 2.

This market-wide Z-score approach differs from the modified Z-score method used in the initial filing-level anomaly experiment.

### Original Stress Episode Definition

| Signal | Early | Late | Missed | Median lead days | False alarms/year |
|---|---:|---:|---:|---:|---:|
| Network anomaly | 8 | 4 | 1 | 27.5 | 0.62 |
| VIX > 25 | 8 | 5 | 0 | 39.5 | 1.37 |
| MD&A tone drop | 3 | 0 | 10 | 40.0 | 0.44 |
| Risk Factors signal | 0 | 0 | 13 | N/A | 0.39 |

### Trailing Stress Episode Definition

| Signal | Early | Late | Missed | Median lead days | False alarms/year |
|---|---:|---:|---:|---:|---:|
| Network anomaly | 12 | 0 | 1 | 24.5 | 0.71 |
| VIX > 25 | 13 | 0 | 0 | 18.0 | 1.47 |
| MD&A tone drop | 3 | 0 | 10 | 50.0 | 0.44 |
| Risk Factors signal | 0 | 0 | 13 | N/A | 0.39 |

The MD&A tone-drop signal provided early warnings for three of the 13 historical stress episodes under both stress definitions.

Although the signal provided relatively long median lead times for the episodes it successfully warned about, it missed approximately 77% of the evaluated episodes.

The Risk Factors signal did not successfully warn before any of the 13 episodes under the tested threshold.

These findings indicate that sentiment may provide complementary warning information but is not sufficiently reliable as a standalone early-warning indicator.

## 11. Expanded Sentiment Predictive Model Evaluation

The expanded filing sentiment features were also included in the updated predictive model evaluation.

The evaluation covered 3,591 test days, including 180 positive observations, representing approximately 5.01% of the test dataset.

| Metric | Baseline (VIX + volatility) | Filing sentiment model |
|---|---:|---:|
| ROC-AUC | 0.6248 | 0.5392 |
| PR-AUC | 0.0896 | 0.0917 |
| Precision | 0.1404 | 0.1038 |
| Recall | 0.1833 | 0.1222 |
| False alarm rate | 0.0592 | 0.0557 |

The filing sentiment model achieved a slightly higher PR-AUC and a lower false alarm rate than the baseline.

However, ROC-AUC, precision, and recall decreased.

The results therefore provide mixed evidence regarding the predictive value of sentiment. The small improvement in PR-AUC does not establish a statistically significant improvement in overall early-warning performance.

## 12. November 2026 Market Stress Case Study

The updated Week 8 analysis examined market conditions during November 2026 using the expanded sentiment dataset.

According to the project data, SPY experienced a peak-to-low decline of approximately 11.46% between October 6 and November 20, 2026.

VIX reached 35.89 on November 20, while trailing 21-day realized volatility reached approximately 31.30% by November 23.

### Warning Timeline

| Indicator | First signal date |
|---|---|
| MD&A tone-drop signal | November 2, 2026 |
| Network anomaly signal | November 4, 2026 |
| VIX above 25 | November 5, 2026 |
| Trailing 21-day volatility reached 25% | November 20, 2026 |

The MD&A tone-drop signal appeared two calendar days before the network anomaly signal, three calendar days before the VIX threshold, and 18 calendar days before the trailing volatility stress threshold was reached.

The lowest MD&A tone-change Z-score during November was approximately -3.03 on November 6.

Average stock correlation also increased from approximately 0.1577 on October 30 to 0.3486 on November 23.

This case study demonstrates that corporate sentiment can sometimes provide advance warning information before traditional financial indicators cross their alert thresholds.

However, the findings represent a single retrospective case study and do not establish consistent predictive reliability or a causal relationship between sentiment changes and subsequent market stress.

## 13. Dashboard Visualization

An interactive sentiment panel was developed using Streamlit to make the NLP findings accessible through the project's dashboard.

The sentiment panel supports:

- Company-level sentiment trends.
- Filing-section filters.
- Sentiment and tone-change visualizations.
- Data coverage metrics.
- Historical sentiment observations.
- Market-wide sentiment visualization.

The expanded market-wide sentiment dataset allows users to explore broader corporate sentiment trends alongside traditional financial indicators and network-based warning signals.

## 14. Limitations

Several limitations affect the interpretation of the NLP findings:

- SEC filings are released periodically rather than daily.
- Carried-forward sentiment scores do not represent independent daily observations.
- The original pilot was concentrated in five large technology companies.
- The expanded selection of large companies may introduce survivorship and selection bias.
- Missing disclosures and repeated Risk Factors can affect sentiment coverage.
- Risk Factors have lower average daily company coverage than MD&A.
- FinBERT may misclassify complex or context-dependent financial language.
- The initial manual spot check showed only 63% agreement with human-assigned labels.
- Sentiment anomaly signals missed most historical stress episodes.
- The expanded sentiment model did not consistently outperform the baseline across evaluation metrics.
- The November 2026 case study represents a single episode and cannot establish general predictive reliability.

Although the expanded sentiment analysis provides additional information about corporate financial conditions, further out-of-sample evaluation is necessary to establish its practical predictive value.

## 15. NLP Conclusion

The NLP component successfully expanded from a five-company pilot to a historical dataset covering 50 companies across all 11 sectors.

The expanded analysis processed 446,597 paragraph observations across 3,826 SEC filings and generated market-wide daily sentiment features with more than 99% sentiment coverage for both MD&A and Risk Factors.

The results consistently showed that Risk Factors contained more negative financial language than MD&A.

Historical evaluation demonstrated that MD&A tone changes could provide early warnings for some market stress episodes, including the promising November 2026 case study.

However, sentiment signals missed most historical stress episodes, and adding sentiment features did not consistently improve predictive model performance.

Overall, financial sentiment is best interpreted as a supplementary source of market stress information rather than a replacement for traditional financial indicators.

## 16. Supporting Project Files

### Notebooks and Implementation

- `notebooks/04_sentiment_2022_sample_original.ipynb`
- `notebooks/04_sentiment_full_corpus.ipynb`
- `notebooks/09_cluster_sentiment_aggregation.ipynb`
- `notebooks/14_anomaly_flags_in_models.ipynb`
- `notebooks/15_alert_lead_time.ipynb`
- `src/sentiment.py`
- `scripts/build_sentiment.py`
- `dashboard/panels/sentiment_panel.py`

### Expanded Data and Evaluation Outputs

- `dashboard/snapshot/sec_sentiment_filings.parquet`
- `dashboard/snapshot/sec_sentiment_market_daily.parquet`
- `notebooks/outputs/rishi_week5/model_metrics.csv`
- `notebooks/outputs/rishi_week6/signal_summary.csv`
- `notebooks/outputs/rishi_week8/summary.json`
- `notebooks/outputs/rishi_week8/daily.csv`
- `notebooks/outputs/rishi_week8/novdec.csv`