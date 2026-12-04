# Stock Network Analysis

**Authors:** Brandon (correlation network, notebook 05), Fatima (absorption ratio, notebook 09), Salah (centrality, notebook 10). Clustering is covered separately in Grace's section.

> **Draft note for the team:** this section was missing from the report folder on December 4, so Rishi drafted it from the executed notebooks and saved outputs. Every number below was taken from those outputs. Brandon, Fatima, and Salah should each read their part and correct anything that does not match what they meant.

## 1. Why a network?

A normal way to measure market risk is to look at one number, like the VIX. A network looks at how the stocks relate to each other. Each stock is a node, and two stocks are linked when their returns are strongly correlated over a recent window. In calm markets, stocks mostly follow their own news, so the network is sparse. In a crisis, investors sell everything at once, correlations jump, and the network fills in. If that tightening starts before prices fall hard, it could work as an early warning.

## 2. The correlation network (Brandon)

Notebook `05_network_analysis.ipynb` builds a network from 60-trading-day windows of daily returns, recalculated every week. Two stocks are linked if their correlation in the window is above 0.55. For each week it records two features:

- **Network density:** the share of all possible stock pairs that are linked.
- **Average correlation:** the mean correlation across all pairs.

The notebook first compares one crisis date with one calm date:

| Date | Network density | Average correlation | Links |
|---|---:|---:|---:|
| October 15, 2008 (financial crisis) | 0.629 | 0.580 | 28,195 |
| October 15, 2017 (calm market) | 0.016 | 0.129 | 1,300 |

During the 2008 crisis, about 63% of all possible pairs were strongly correlated, compared with under 2% in a quiet 2017 market.

The full weekly history is saved in `network_features.parquet`, with 1,131 weekly windows from April 2005 to November 2026. Across the labeled stress episodes, density averaged 0.49 compared with 0.13 outside them, and average correlation averaged 0.51 compared with 0.30. The highest density, 0.94, came during the COVID-19 crash in March 2020. Density is one of the inputs to the anomaly detector described in Rishi's section.

One thing to keep in mind is that this network uses raw correlations. When the whole market drops together, nearly every pair becomes correlated, so density mostly tracks the same "everything moves together" effect as average correlation. That is useful for spotting stress, but it does not say much about *which* stocks are driving it. The next two measures try to address that.

## 3. Absorption ratio (Fatima)

The absorption ratio (Kritzman et al., 2011) uses principal component analysis to ask how much of the total movement in stock returns is explained by a small number of common factors. A higher ratio means the market is more "tightly coupled," so a shock can spread more easily.

Notebook `09_absorption_ratio.ipynb` uses rolling 252-trading-day (one-year) windows, updated about every 21 trading days, keeps stocks with at least 90% of returns available, standardizes the returns, and measures the share of variance explained by the top 10 components. This gives 250 monthly values from December 2005 to October 2026. As an example, for one window with 481 stocks the ratio was 0.49, meaning 10 components out of 481 explained about 49% of all the variation. The ratio rose during the 2008 financial crisis and again in 2020.

Because this version uses a one-year window, it is slow to react and works better for describing the long-run level of market coupling than for early warning. Rishi's 60-day version, with the number of components set to one fifth of the window's rank, is the one used in the anomaly detector.

## 4. Centrality concentration (Salah)

Notebook `10_centrality_concentration.ipynb` asks a different question: is influence in the network spread across many stocks, or concentrated in a few hubs? It uses the team's recommended network from `src/clustering.py`: returns with the equal-weighted market move removed, keeping only the strongest 5% of positive links. Removing the market move matters, because otherwise every crisis just looks like "all stocks are hubs."

For 1,087 windows it computes how unequal the stocks' link strengths are (a Gini coefficient), the share of total strength held by the top 10 stocks, and degree centralization. Three findings stand out:

- **These measures are new information.** Their rank correlations with average correlation are between -0.04 and 0.06, so they are not just repeating it. A version built on raw correlations instead was 0.95 correlated with average correlation, which confirms that the market adjustment is needed.
- **They rise slightly in stress.** The Gini coefficient averaged 0.438 in stress episodes and 0.408 in calm periods, and the top-10 share averaged 0.293 and 0.277.
- **The hubs make sense.** Before the 2011 and 2020 episodes, the most connected stocks were mostly utilities (for example NEE, DUK, XEL, and SO), and before Lehman in 2008 they were mostly energy stocks (XOM, CVX, COP, SLB). Before August 2007 the list mixed utilities with banks and insurers (WFC, FITB, AFL).

In the pre-episode test, 6 of 13 episodes had a mean z-score above 0.5 in the 60 days before the start for the Gini and top-10 measures, compared with 5 of 13 for average correlation. That is only a small edge, so we report centrality as a descriptive tool rather than a warning signal.

## 5. What we take from this

All three approaches agree that the market becomes much more connected during stress. The raw correlation network and the absorption ratio capture this clearly but mostly measure the same thing as average correlation. The market-adjusted network adds information about structure, like which sectors act as hubs, but it did not turn into a strong early-warning signal on its own. In Salah's stricter false-alarm test, the best network signal (average correlation z ≥ 1.5) warned of 1 of 9 episodes in the 2010-2026 test period (`notebooks/outputs/salah_week6/false_alarms_overall.csv`). The connectedness measures are most useful when fed into the anomaly detector, which is evaluated in Rishi's section, and the community structure is studied in Grace's clustering section.

## 6. Limitations

- The 0.55 cutoff in notebook 05 and the strongest-5% rule in notebook 10 were chosen by the team, not estimated, and different cutoffs would change the density values.
- The networks use only stocks that Yahoo still has prices for, so they underrepresent firms that failed (see Rishi's section).
- Sector labels are each company's current sector for every date.
- Rolling windows react with a delay and stay elevated for weeks after a shock.

## Supporting files

- Notebooks: `05_network_analysis.ipynb`, `09_absorption_ratio.ipynb`, `10_centrality_concentration.ipynb`
- Code: `src/windows.py`, `src/clustering.py`, `src/centrality.py`
- Outputs: `data/processed/network_features.parquet` (dashboard copy in `dashboard/snapshot/`), `data/processed/features/absorption_ratio_252d.csv`, `data/processed/features/centrality_60d.parquet`

## References

Kritzman, M., Li, Y., Page, S., & Rigobon, R. (2011). Principal components as a measure of systemic risk. *The Journal of Portfolio Management, 37*(4), 112-126.
