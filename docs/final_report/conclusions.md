# Conclusions and Future Directions

**Author:** Fatima (edited for wording and checked against the saved outputs by Rishi on December 4, 2026)

## 1. Project overview

The goal of this project was to build an early-warning system for U.S. stock market stress that combines standard market indicators, stock network analysis, anomaly detection, volatility forecasting, and sentiment from company filings. We wanted to know whether changes in how stocks move together, in financial conditions, or in the tone of company filings show up before major stress periods.

The price data covers S&P 500 stocks from 2005 to November 2026, and the filing sentiment covers 2006 to 2026. We also built an interactive Streamlit dashboard that shows the market indicators, network measures, sentiment, anomaly alerts, and volatility forecasts in one place.

## 2. Key findings

### 2.1 Standard market indicators

The VIX and realized volatility were very good at recognizing stress that was already happening. In our first test, a combined indicator model reached a ROC-AUC of 0.9577 compared with 0.9479 for the VIX alone, and raised recall from 75.56% to 88.89%, but it also produced more false alarms and lower precision.

Once we used stricter walk-forward testing and delayed the Fed indexes by their publication lag, that advantage went away, and the VIX alone did better. When the question became "will stress start in the next few weeks?", every model was close to a coin flip. The main takeaway is that recognizing stress is much easier than predicting it, and the VIX remains a hard baseline to beat.

### 2.2 Network analysis and anomaly detection

Stocks became much more connected during stress. Average correlation was about 0.52 inside stress episodes and 0.30 outside, and the share of strongly linked stock pairs rose from about 13% to about 49%.

As a standalone alarm, the network anomaly signal warned early for 8 of the 13 historical episodes using the original start dates, with a median lead time of 27.5 trading days. Using the later trailing start dates, it warned early for 12 of 13 with a median lead of 24.5 days.

| Measure | Network anomaly | VIX > 25 |
|---|---:|---:|
| Original start: early warnings | 8 of 13 | 8 of 13 |
| Original start: median lead (days) | 27.5 | 39.5 |
| Original start: false alarms per year | 0.62 | 1.37 |
| Trailing start: early warnings | 12 of 13 | 13 of 13 |
| Trailing start: median lead (days) | 24.5 | 18.0 |
| Trailing start: false alarms per year | 0.71 | 1.47 |

The network signal had roughly half as many false alarms as VIX above 25 under both definitions. But it was usually not faster: episode by episode, it fired before VIX above 25 in only 4 of 13 episodes. It did best on crises that built up over several weeks and worst on sudden shocks like the 2010 flash crash and COVID-19. Network analysis works best as a second opinion next to the standard indicators, not as a replacement for them.

### 2.3 Volatility forecasting

We compared three ways to forecast SPY volatility over the next 20 trading days.

| Forecasting approach | Walk-forward RMSE |
|---|---:|
| Persistence (use recent volatility) | 0.087 |
| HAR-style regression | 0.075 |
| HAR plus cluster features | 0.084 |

The HAR-style model had the lowest error overall and beat persistence in all four market periods we checked. Adding cluster features helped in some periods (2010-2012, COVID, and 2022-2026) but hurt in 2013-2019, and never beat the HAR model overall. A simple, well-built baseline was hard to beat.

### 2.4 Sentiment from company filings

The NLP work grew from a five-company pilot into a dataset covering 50 companies across all 11 sectors. FinBERT scored paragraphs from the MD&A and Risk Factors sections of 10-K and 10-Q filings.

| Measure | Value |
|---|---:|
| Companies | 50 |
| Sectors | 11 |
| SEC filings with sentiment scores | 3,826 |
| Filing-section records | 7,125 |
| Paragraphs scored (summed over records) | 446,597 |
| Market-wide daily observations | 5,256 |
| MD&A daily coverage | 99.70% |
| Risk Factors daily coverage | 99.54% |

Risk Factors sections were much more negative than MD&A sections (average sentiment of -0.52 vs. -0.01 per filing), which mostly reflects the standard legal language in Risk Factors rather than real bad news.

As a warning signal, the MD&A tone drop warned early for 3 of the 13 episodes, with a median lead of 40 trading days on the original start dates (50 on the trailing ones). It had about 0.44 false alarms per year but missed 10 episodes. The Risk Factors signal never warned early. Sentiment can add some information, but it is not reliable enough to use on its own.

## 3. Prediction models

The final model test had 3,591 test days with 180 positive days (an episode starting within the next 20 trading days).

| Model | ROC-AUC | PR-AUC | Recall | False alarm rate |
|---|---:|---:|---:|---:|
| Baseline: VIX and volatility | 0.6248 | 0.0896 | 0.1833 | 0.0592 |
| + network z-scores | 0.6015 | 0.0637 | 0.1278 | 0.1023 |
| + z-scores and Isolation Forest | 0.4912 | 0.0449 | 0.1833 | 0.1759 |
| + filing sentiment | 0.5392 | 0.0917 | 0.1222 | 0.0557 |

The baseline had the best ROC-AUC. The sentiment model had a slightly higher PR-AUC and a slightly lower false alarm rate, but worse recall, precision, and ROC-AUC. Adding network features made the model worse. More features and more complex models did not make the warnings more reliable.

## 4. November 2026 case study

The November 2026 selloff gave us a recent example to look at. In our data, SPY fell about 11.46% from its October 6 high to its November 20 low. The VIX reached 35.89 on November 20, and trailing 21-day realized volatility was about 31.3% by November 23.

| Date | First signal |
|---|---|
| November 2, 2026 | MD&A tone drop |
| November 4, 2026 | Network anomaly alarm |
| November 5, 2026 | VIX above 25 |
| November 20, 2026 | Trailing 21-day volatility reached 25% |

The sentiment signal came two calendar days before the network alarm, three before the VIX crossed 25, and 18 before volatility crossed 25%. Average stock correlation also rose from about 0.158 on October 30 to 0.349 on November 23.

This is a good example of the different signals working together, but it is one case. Sentiment missed most earlier episodes, so November 2026 should be seen as a promising example and not as proof that the system works. The analysis was also done after the fact with the refreshed data, not live.

## 5. What the project produced

- One historical dataset combining market, network, volatility, and sentiment features, built on a point-in-time list of S&P 500 members
- A stock network framework for tracking how connected the market is
- An anomaly detector for unusual network behavior
- A FinBERT sentiment pipeline covering 50 companies in all 11 sectors
- A common lead-time test for comparing every warning signal the same way
- Robustness checks across volatility windows and prediction horizons
- A walk-forward volatility forecasting comparison
- An interactive dashboard with captions and hover explanations for each chart

The project also showed why it matters to judge a warning system on lead time, missed episodes, and false alarms, and not just on a single accuracy score.

## 6. Limitations

The Limitations section covers these in detail. In short:

- **Prediction is weak.** Early-warning models did much worse than same-day models, and neither network nor sentiment features consistently helped.
- **Stress labels use future data.** The original labels use a centered volatility window, so they are an answer key only. The trailing start dates are realistic but come after stress has begun.
- **Few episodes.** There are 13 episodes in total and 9 in the model test period, so one episode moves a hit rate a lot.
- **Filings are slow.** Filings come out quarterly, so the daily sentiment values are mostly carried forward and do not represent new information each day.
- **FinBERT makes mistakes.** In a manual spot check it agreed with a human reader about 63% of the time.
- **Results depend on the market regime.** Slow-building crises were easier to warn about than sudden shocks.
- **Selection and survivorship bias.** The sentiment sample is 50 large companies, and Yahoo is missing prices for many firms that failed or were acquired.
- **No significance tests.** We did not compute confidence intervals or significance tests, so small differences like the sentiment model's PR-AUC gain should be read carefully.
- **Not tested live.** The lead-time and model notebooks were rerun on November 24, 2026 with data through November 23, and the numbers in this report were checked against those saved outputs on December 4. Real-time testing is still needed.

## 7. Future directions

1. **More text data.** Expand sentiment to more S&P 500 companies and add faster sources such as earnings call transcripts and news.
2. **Better sentiment scoring.** Label more filing paragraphs by hand to measure and improve accuracy, and try finance-specific models or fine-tuning.
3. **Better alert thresholds.** Choose thresholds on a training period only, try adaptive thresholds, and test ways of combining signals.
4. **Stricter timing.** Use point-in-time (vintage) versions of the Fed indexes and keep all testing strictly chronological.
5. **Regime-aware models.** Look at when network, sentiment, or standard indicators work best.
6. **Statistics.** Add confidence intervals and significance tests, and gather more episodes (other countries or earlier years).
7. **Dashboard.** Add automatic data updates, adjustable thresholds, and explanations for past alerts.

## 8. Final conclusion

This project shows that standard indicators, stock networks, volatility forecasts, and filing sentiment can be brought together into one market stress monitoring system. Standard indicators like the VIX remain the strongest benchmark. The network anomaly signal gave useful warnings with fewer false alarms than a simple VIX threshold, but it was not consistently faster and did not help the prediction models. Sentiment looked promising in November 2026 but missed most past episodes.

Overall, the project does not give a reliable way to predict market crises. What it does show is that looking at several kinds of information together gives a fuller picture of developing stress than any single indicator. The system is best used as a supporting monitoring tool, and with more data, better calibrated alerts, and live testing it could be a good starting point for further work.
