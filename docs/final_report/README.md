# Final Report Sections

Suggested order for the final report:

| # | Section | File | Author |
|---|---|---|---|
| 1 | Data, stress labels, network anomaly detection, alert lead time | `data_and_anomaly_detection.md` | Rishi |
| 2 | Stock network analysis | `network_analysis.md` | Brandon, Fatima, Salah (drafted by Rishi, needs their review) |
| 3 | Clustering and volatility forecasting | `Clustering_and_Forecasting_Results.md` | Grace |
| 4 | NLP and filing sentiment | `nlp.md` | Fatima |
| 5 | Evaluation, backtesting, and robustness | `evaluation.md` | Fatima (sections 8 to 10 completed by Rishi) |
| 6 | Limitations | `limitations.md` | Salah |
| 7 | Conclusions and future directions | `conclusions.md` | Fatima |

## Fact check (December 4, 2026)

Every number in these files was checked against the saved outputs in `notebooks/outputs/`, `dashboard/snapshot/`, and the executed notebooks. Changes made:

- `evaluation.md` was cut off in the middle of the trailing-start table in every December 2 version. The table, a summary of findings, and a limits list were added, and the wording was simplified.
- `limitations.md`: network false alarms under the trailing start updated from 0.67 to 0.71 per year; the sentence saying the 50-firm sentiment results were not available was replaced with those results; the February 2020 forecast example was corrected (about 11-13% forecast vs. about 80% realized).
- `conclusions.md`: data span corrected (prices start in 2005, filings in 2006); the note about the pipeline not being rerun was replaced with the actual rerun date; wording simplified.
- `nlp.md`: minimum history for the market-wide z-score corrected from 120 to 126 days; some wording simplified.
- `Clustering_and_Forecasting_Results.md`: all numbers matched; added a note that the dashboard snapshot now has one extra (November 11) clustering snapshot.
- `network_analysis.md` and `data_and_anomaly_detection.md` are new.
