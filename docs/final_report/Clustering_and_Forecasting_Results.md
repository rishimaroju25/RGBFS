
# Clustering and Volatility Forecasting: Final Results and Interpretation

##### author: Grace

# 1. Clustering Results

## 1.1 Analytical approach

The clustering analysis evaluated how relationships among S&P 500 stocks changed over time and whether correlation-based communities aligned with traditional industry sectors. Using rolling 60-trading-day windows evaluated at approximately 20-day intervals, the analysis constructed networks from market-adjusted return correlations. It retained the strongest 5% of positive relationships and applied weighted Louvain community detection. The recommended configuration was used consistently for the updated historical analysis.

## 1.2 Historical network structure

*Note (checked December 4, 2026): the numbers below come from the run through October 14, 2026. The dashboard copy (`dashboard/snapshot/clusters_market_adjusted_20d.parquet`) was later refreshed and has one more snapshot, November 11, 2026, with 500 stocks and 20 communities. The medians are unchanged at three decimals (modularity 0.561, ARI 0.244, stability 0.377). The walk-forward forecasting numbers in Section 2.3 and 2.4 were recomputed from `dashboard/snapshot/walk_forward_predictions.csv` and match exactly.*

The completed analysis produced 271 historical snapshots between April 27, 2005, and October 14, 2026, together with 103,182 stock–community membership records. The median network contained 374 stocks and seven communities. Median modularity was 0.5610, suggesting identifiable separation into groups under the selected network construction method. Median density was 0.0502, consistent with the sparse, strongest-link selection rule. The largest community contained a median 23.89% of stocks, so no single detected community typically dominated the network.

| Clustering measure      | Median | Observed range |
|-------------------------|--------|----------------|
| Communities             | 7      | 4–15           |
| Modularity              | 0.5610 | 0.4017–0.6734  |
| Stocks per network      | 374    | 263–498        |
| Network density         | 0.0502 | 0.0500–0.0628  |
| Largest community share | 0.2389 | 0.1463–0.4231  |
| Sector ARI              | 0.2442 | 0.0906–0.4609  |
| Community stability     | 0.3774 | 0.1177–0.8037  |

## 1.3 Community stability and sector agreement

Median community stability was 0.3774, with a range of 0.1177–0.8037. Thus, the network repeatedly exhibited community structure, but membership patterns changed between successive snapshots. Agreement with supplied sector classifications was modest: the median Adjusted Rand Index (ARI) was 0.2442. This indicates that return-correlation communities only partially resembled standard industry groupings. The analysis is descriptive; the observed differences alone do not establish a causal mechanism or prove that network features predict future market conditions.

## 1.4 Clustering limitations

Sector labels were not fully point-in-time historical classifications, and sector definitions changed during the study period. Consequently, sector-alignment statistics are approximate. Results also depend on correlation adjustment, window length, edge-selection density, and community-detection settings. In particular, low density partly reflects the chosen strongest-5%-link rule and should not be interpreted as an independently discovered market property.

# 2. Forecasting Results

## 2.1 Forecast target and models

The forecasting experiments predicted the annualized realized volatility of SPY over the subsequent 20 trading days. Three models were compared: (1) persistence using recent realized volatility, (2) a HAR-style regression using 5-, 20-, and 60-day volatility measures, and (3) an expanded volatility-plus-clusters regression incorporating network and clustering features. Accuracy was assessed with mean absolute error (MAE), root mean squared error (RMSE), and R². Lower MAE and RMSE indicate smaller forecast errors.

## 2.2 Chronological holdout evaluation (Week 5)

The initial chronological evaluation contained 806 test observations from July 17, 2023, to September 30, 2026. The HAR-style model achieved the lowest MAE (0.043533) and RMSE (0.070287). Adding clustering features increased test RMSE to 0.077053, approximately 9.63% above the HAR-style model. All three models had negative test R², indicating weak squared-error performance against the retrospective test-set mean benchmark in this period.

| Model                 | Test MAE | Test RMSE | Test R²   |
|-----------------------|----------|-----------|-----------|
| Persistence           | 0.049287 | 0.081635  | −0.380014 |
| HAR-style             | 0.043533 | 0.070287  | −0.022990 |
| Volatility + clusters | 0.055302 | 0.077053  | −0.229446 |

## 2.3 Walk-forward evaluation (Week 6)

The expanding-window walk-forward experiment generated 4,091 forecasts per model across 205 evaluation folds, from June 25, 2010, through September 30, 2026. The evaluation used a minimum initial training history of 1,260 observations, with periodic refitting and a restriction that training targets mature before each forecast origin. The HAR-style model again performed best overall: RMSE was 0.075116 and R² was 0.283343. Its RMSE was approximately 13.55% lower than persistence. The clustering-enhanced model recorded RMSE of 0.083755, approximately 11.50% higher than HAR-style.

| Model                 | Forecasts | MAE      | RMSE     | R²       |
|-----------------------|-----------|----------|----------|----------|
| Persistence           | 4,091     | 0.052027 | 0.086887 | 0.041159 |
| HAR-style             | 4,091     | 0.046569 | 0.075116 | 0.283343 |
| Volatility + clusters | 4,091     | 0.052376 | 0.083755 | 0.109026 |

## 2.4 Performance during stress periods

In the walk-forward analysis, 3,715 forecast observations were classified as normal conditions and 376 as stress conditions. Errors were substantially higher during stress. The clustering-enhanced model had a slightly lower stress-period MAE than HAR-style (0.113181 versus 0.114413), but HAR-style retained a lower stress RMSE (0.179467 versus 0.183938). This isolated MAE advantage does not demonstrate a statistically significant or consistently better stress-period forecast.

| Model                 | Normal MAE | Stress MAE | Stress RMSE |
|-----------------------|------------|------------|-------------|
| Persistence           | 0.043383   | 0.137429   | 0.211638    |
| HAR-style             | 0.039702   | 0.114413   | 0.179467    |
| Volatility + clusters | 0.046222   | 0.113181   | 0.183938    |

## 2.5 Forecasting limitations

Adjacent 20-day forecast targets overlap, so forecast errors are serially dependent. The expanded linear regression also generated some negative volatility forecasts, which are not economically meaningful. The exact point-in-time availability of all upstream network features should be checked before interpreting the experiment as fully deployable. These results describe model performance in the tested samples and specifications; they do not establish statistical significance or rule out value from alternative clustering features and nonlinear models.

# 3. Overall Interpretation

The two analyses provide complementary findings. Correlation-based clustering captured identifiable, time-varying structures that were not fully represented by sector labels. Yet those descriptive features did not translate into an overall forecasting improvement when appended to the tested HAR-style volatility regression. Across both the chronological holdout and walk-forward evaluations, the volatility-only HAR-style model achieved the strongest overall performance. The project therefore supports clustering as a useful exploratory representation of market organization, while emphasizing that predictive value must be demonstrated independently through leakage-aware out-of-sample tests.

# 4. Suggested Figures and Source Notebooks

Recommended figures for the team’s final report: (1) community count and modularity over time, (2) sector-fragmentation heatmap, (3) model comparison from the chronological test, and (4) walk-forward forecasting error comparison. Insert figures from the executed notebooks with numbered captions after the team establishes a common report template.

Source notebooks: notebooks/07_clustering_over_time.ipynb (recommended historical clustering); notebooks/10_volatility_forecasting.ipynb (chronological model comparison); notebooks/11_walk_forward_forecasting.ipynb (walk-forward results). This document reports experimental findings rather than a peer-reviewed literature review; the final report should add its project references and citations consistently.
