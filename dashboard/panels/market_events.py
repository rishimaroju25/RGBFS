"""Market stress features and current events panel (Week 8, Rishi).

Plots any feature over any window with the labeled stress episodes, the
network alarm and dated events marked, and shows how the market reacted to
major events, the biggest spikes since 2006, sector moves and a sourced
November 2026 news timeline. Every chart, number and column has a hover
explanation, and a glossary explains the terms.

Reads (run `python scripts/nov2026_event_study.py` after a data refresh):
  notebooks/outputs/rishi_week8/daily.csv          features per trading day
  notebooks/outputs/rishi_week8/events.csv         event study
  notebooks/outputs/rishi_week8/spikes.csv         biggest moves
  notebooks/outputs/rishi_week8/sectors.csv        sector ETF returns, Nov 2026
  notebooks/outputs/rishi_week8/news_nov2026.csv   news timeline with sources
  notebooks/outputs/rishi_week8/summary.json       headline numbers
  docs/stress_periods.csv                          labeled episodes

Set RGBFS_DATA_ROOT to point at a different repo copy (used for test runs).
"""
import json
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from dashboard.compat import full_width
except ImportError:  # loaded by file path, or another "dashboard" package is installed
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("rgbfs_compat", Path(__file__).resolve().parents[1] / "compat.py")
    _compat = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_compat)
    full_width = _compat.full_width

ROOT = Path(os.environ.get("RGBFS_DATA_ROOT", Path(__file__).resolve().parents[2]))
OUT = Path("notebooks") / "outputs" / "rishi_week8"

# ---------------------------------------------------------------- words
FEATURES = {
    "SPY": ("S&P 500 ETF price (SPY)", "${:,.0f}", None,
            "Price of SPY, a fund that tracks the S&P 500 (about 500 of the largest US companies). "
            "Treat it as \"the stock market\": when the line falls, stocks are losing value."),
    "vol21": ("21-day volatility, annualized", "{:.0%}", 0.25,
              "How much the S&P 500 has swung day to day over the last 21 trading days (about a month), "
              "scaled to a yearly number. Calm markets are often around 10 to 15%. The red dashed line at "
              "25% is our project's stress line."),
    "VIXCLS": ("VIX (fear index)", "{:.1f}", 25,
               "The \"fear index.\" It comes from S&P 500 option prices and shows how much movement traders "
               "expect over the next 30 days. Under 20 is calm; above the red dashed line at 25 usually means fear."),
    "avg_corr_60d": ("Average stock correlation (60-day)", "{:.2f}", None,
                     "On average, how much S&P 500 stocks move together, from 0 (independently) to 1 (in "
                     "lockstep), over the last 60 trading days. In a panic investors sell everything at once, "
                     "so this jumps."),
    "absorption_250d": ("Absorption ratio", "{:.2f}", None,
                        "The share of all stock movement explained by a few market-wide forces (Kritzman et al., "
                        "2011). Higher means the market is tightly coupled and more fragile: one shock spreads everywhere."),
    "z_composite": ("Network anomaly score (z)", "{:.2f}", 2,
                    "Our network anomaly score: the average of the network measures' z-scores, i.e. how unusual "
                    "today's correlation and absorption readings are versus the past year, in standard deviations. "
                    "0 is normal; 2 or more (red dashed line) is unusual. The alarm (green marks) fires when any "
                    "single measure reaches 2, or when the Isolation Forest model flags the week."),
    "BAMLH0A0HYM2": ("High-yield credit spread (%)", "{:.2f}%", None,
                     "The extra interest that riskier (\"junk-rated\") companies pay to borrow compared with the "
                     "US government, in percentage points. It widens when lenders worry that companies will fail."),
    "STLFSI4": ("St. Louis Fed stress index", "{:.2f}", 0,
                "The St. Louis Fed Financial Stress Index, built weekly from many market measures (interest rates, "
                "credit spreads, volatility). 0 (red dashed line) is normal; above 0 means more stress than usual."),
    "T10Y2Y": ("10-year minus 2-year Treasury yield", "{:.2f}", 0,
               "The 10-year US Treasury interest rate minus the 2-year rate. Below 0 (red dashed line) is an "
               "\"inverted yield curve,\" which has often come before recessions."),
    "mdna_sentiment": ("Filing tone, MD&A (50 firms)", "{:.2f}", None,
                       "Average tone of the MD&A section (where managers explain their results) in 50 large "
                       "companies' latest 10-K and 10-Q reports, scored by FinBERT, an AI model for financial text: "
                       "+1 positive, 0 neutral, -1 negative. It only changes when new reports are filed."),
    "mdna_tone_change_z": ("Filing tone change, MD&A (z)", "{:.2f}", -2,
                           "How much that MD&A tone just changed versus each company's previous report, compared "
                           "with the past year (a z-score). -2 or lower (red dashed line) is an unusually sharp "
                           "turn negative."),
    "risk_sentiment": ("Filing tone, new risk factors", "{:.2f}", None,
                       "Tone of new risk-factor paragraphs (risks companies added that were not in their recent "
                       "reports), scored by FinBERT. It is almost always negative because it lists risks; watch for "
                       "it getting more negative."),
}
WINDOWS = {"Oct to Nov 2026": "2026-10-01", "2026 so far": "2026-01-01",
           "2020 to 2026": "2020-01-01", "2006 to 2026": "2006-01-01"}
GLOSSARY = [
    ("S&P 500 and SPY", "The S&P 500 is an index of about 500 of the largest US companies; people use it as shorthand for \"the stock market.\" SPY is a fund that tracks it, so its price moves with the index."),
    ("Volatility", "How much prices swing up and down. We measure it over the last 21 trading days (about one month) and scale it to a yearly number. Calm markets are often around 10 to 15%."),
    ("Stress episode (red bands)", "Our definition of market stress: a stretch when S&P 500 volatility is at or above 25%. We found 13 of them from 2007 to 2025, such as Lehman in 2008, COVID in 2020 and the 2025 tariffs. These are what we try to warn about."),
    ("VIX", "The \"fear index.\" It is calculated from S&P 500 option prices and shows how much movement traders expect over the next 30 days. Under 20 is calm; above 25 usually means fear."),
    ("Correlation", "How much stocks move together, from 0 (independently) to 1 (in lockstep). In a panic everything is sold at once, so average correlation jumps."),
    ("Network", "We treat the 500 stocks as a network: each stock is a dot, and two dots are linked when their prices move together. A crisis turns a loose network into one tight knot."),
    ("Absorption ratio", "The share of all stock movement explained by a few market-wide forces (Kritzman et al., 2011). Higher means the market is more tightly coupled and fragile."),
    ("Z-score", "How unusual a number is compared with its own past year, in standard deviations. 0 is normal; 2 or more is rare (it happens only a few percent of the time)."),
    ("Network alarm (green marks)", "Our early-warning signal. It turns on when any network measure (average correlation, absorption ratio, or how fast they are rising) has a z-score of 2 or more, or when an Isolation Forest model flags the week as unusual in the stressed direction. It is updated weekly using only past data."),
    ("Isolation Forest", "A machine-learning model that finds data points unlike the rest. We retrain it each year on past data only and flag the most unusual 5% of weeks."),
    ("High-yield credit spread", "The extra interest that riskier companies pay to borrow compared with the US government. It widens when lenders worry that companies will fail."),
    ("St. Louis Fed stress index (STLFSI4)", "A weekly index the Federal Reserve Bank of St. Louis builds from many market measures (interest rates, credit spreads, volatility). 0 is normal; above 0 means more stress than usual."),
    ("Yield curve (10-year minus 2-year)", "Long-term minus short-term US government interest rates. Below 0 is an \"inverted\" curve, which has often come before recessions."),
    ("Filing tone (FinBERT)", "Companies file annual (10-K) and quarterly (10-Q) reports with the SEC. FinBERT, an AI model trained on financial text, labels each paragraph positive (+1), neutral (0) or negative (-1). We average it for 50 large companies. MD&A is the section where managers explain results; risk factors list what could go wrong."),
    ("ETF", "Exchange-traded fund: a basket of stocks you can buy as one share. Sector ETFs (XLK for technology, XLE for energy, and so on) hold the S&P 500 stocks of one industry."),
    ("Day 0", "The first trading day on which the market could react to an event. For an election held on a Tuesday, it is Wednesday."),
]
SECTOR_NAMES = {"XLK": "Technology", "XLI": "Industrials", "XLY": "Consumer discretionary", "XLE": "Energy",
                "XLB": "Materials", "XLF": "Financials", "XLV": "Health care", "XLU": "Utilities",
                "XLP": "Consumer staples"}


def _bool(s):
    return s.astype(str).str.lower().isin(["true", "1", "1.0"])


@st.cache_data(ttl=300)
def load_data(root):
    root = Path(root)
    out = root / OUT
    daily = pd.read_csv(out / "daily.csv", index_col="date", parse_dates=True)
    events = pd.read_csv(out / "events.csv", parse_dates=["date"])
    spikes = pd.read_csv(out / "spikes.csv", parse_dates=["date"])
    sectors = pd.read_csv(out / "sectors.csv", index_col=0)
    news = pd.read_csv(out / "news_nov2026.csv", parse_dates=["date"]) if (out / "news_nov2026.csv").exists() else None
    summary = {r["metric"]: r for r in json.load(open(out / "summary.json"))["rows"]}
    episodes = pd.read_csv(root / "docs" / "stress_periods.csv", parse_dates=["start", "end"])
    return daily, events, spikes, sectors, news, summary, episodes


def _pct(v):
    return "n/a" if pd.isna(v) else f"{v:+.1%}"


def _feature_chart(daily, episodes, events, news, key, start):
    label, fmt, line, desc = FEATURES[key]
    d = daily.loc[start:]
    s = d[key]
    end = d.index.max()
    fig = go.Figure()
    # stress episodes
    for _, e in episodes.iterrows():
        if e.end < pd.Timestamp(start) or e.start > end:
            continue
        fig.add_vrect(x0=max(e.start, pd.Timestamp(start)), x1=min(e.end, end), fillcolor="#d62728",
                      opacity=0.13, line_width=0, layer="below")
        mid = max(e.start, pd.Timestamp(start)) + (min(e.end, end) - max(e.start, pd.Timestamp(start))) / 2
        fig.add_trace(go.Scatter(x=[mid], y=[s.max()], mode="markers", marker=dict(size=14, color="rgba(214,39,40,0.35)", symbol="square"),
                                 showlegend=False,
                                 hovertemplate=f"<b>Red band: stress episode</b><br>{e['name']}<br>"
                                               f"{e.start:%b %d, %Y} to {e.end:%b %d, %Y}<br>"
                                               "S&P 500 volatility stayed at or above 25%.<extra></extra>"))
    # danger line
    if line is not None:
        fig.add_hline(y=line, line_dash="dash", line_color="#d62728")
        fig.add_trace(go.Scatter(x=[d.index.min()], y=[line], mode="markers", marker=dict(size=10, color="#d62728", symbol="line-ew-open"),
                                 showlegend=False,
                                 hovertemplate=f"<b>Red dashed line: danger level {fmt.format(line)}</b><br>"
                                               "Readings past this line signal stress for this feature.<extra></extra>"))
    # feature line
    carry = _bool(d["vix_is_carry"]) if "vix_is_carry" in d else pd.Series(False, index=d.index)
    note = ["<br>(repeated: FRED had not published this day yet)" if (c and key == "VIXCLS") else "" for c in carry]
    fig.add_trace(go.Scatter(x=s.index, y=s.values, mode="lines", name=label, line=dict(color="#1f77b4", width=2),
                             customdata=note,
                             hovertemplate=f"<b>%{{x|%b %d, %Y}}</b><br>{label}: %{{y:.3f}}%{{customdata}}<br>"
                                           f"<i>Blue line = the feature you picked.</i><extra></extra>"))
    # network alarm marks along the bottom
    ymin = s.min()
    alarm = d.index[d["alert"].fillna(0).astype(float).eq(1)]
    if len(alarm):
        fig.add_trace(go.Scatter(x=alarm, y=[ymin] * len(alarm), mode="markers", name="Network alarm on",
                                 marker=dict(symbol="line-ns-open", size=10, color="#2ca02c", line=dict(width=3)),
                                 hovertemplate="<b>%{x|%b %d, %Y}: network alarm on</b><br>Stocks were moving together "
                                               "unusually. If this turns on shortly before a red band, that is an early "
                                               "warning.<extra></extra>"))
    # events
    short = pd.Timestamp(start) >= pd.Timestamp("2026-10-01")
    ev = (news.rename(columns={"what": "text", "topic": "tag"}) if (short and news is not None)
          else events.rename(columns={"event": "text", "category": "tag"}))
    ev = ev[(ev.date >= pd.Timestamp(start)) & (ev.date <= end)]
    for t in ev.date:
        fig.add_vline(x=t, line_dash="dot", line_color="#7f7f7f", line_width=1)
    if len(ev):
        fig.add_trace(go.Scatter(x=ev.date, y=[s.max()] * len(ev), mode="markers", name="Event",
                                 marker=dict(symbol="triangle-down", size=11, color="#7f7f7f"),
                                 customdata=list(zip(ev.tag, ev.text)),
                                 hovertemplate="<b>%{x|%b %d, %Y}: %{customdata[0]}</b><br>%{customdata[1]}<br>"
                                               "<i>Grey dotted line = an event.</i><extra></extra>"))
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=30, b=10), hovermode="closest",
                      legend=dict(orientation="h", y=1.08, x=0), yaxis_title=label)
    return fig


def render_market_events_panel():
    st.title("Market stress features and current events")
    try:
        daily, events, spikes, sectors, news, summary, episodes = load_data(str(ROOT))
    except FileNotFoundError as err:
        st.error(f"Missing data: {err}. Run `python scripts/nov2026_event_study.py` after a data refresh.")
        return

    dd, wk, n23 = summary["spy_drawdown"], summary["spy_week"], summary["spy_nov23"]
    st.write(f"From its {dd['note'][:10]} high to its {dd['date']} low, SPY fell **{abs(dd['value']):.1%}**. "
             f"The network alarm turned on **{summary['first_alert']['date']}**, VIX first closed above 25 on "
             f"**{summary['first_vix25']['date']}**, and 21-day volatility reached the 25% stress line on "
             f"**{summary['first_vol25']['date']}**. Data through {summary['last_date']['date']}.")
    st.caption("Hover over any number, chart point, menu or column heading (the ? icons and table headers) "
               "to see what it means. The glossary below explains every term.")

    with st.expander("How to read this page (glossary)"):
        for term, text in GLOSSARY:
            st.markdown(f"**{term}:** {text}")

    c = st.columns(4)
    c[0].metric("SPY, Nov 13 to 20", _pct(wk["value"]), f"{_pct(n23['value'])} on Nov 23",
                help="How much SPY (the S&P 500 fund) lost from the Nov 12 close to the Nov 20 close: seven losing "
                     "days in a row, led by AI and chip stocks after Nvidia's CEO left. The smaller number is the "
                     "one-day bounce on Nov 23, when he was brought back.")
    c[1].metric(f"VIX peak ({summary['vix_peak']['date']})", f"{summary['vix_peak']['value']:.2f}",
                help="The highest VIX ('fear index') close this fall. VIX measures how much the S&P 500 is expected "
                     "to move over the next 30 days. It was 16.61 on Nov 4; 35 is a level seen only in serious selloffs.")
    c[2].metric("Average stock correlation", f"{summary['corr_now']['value']:.2f}",
                f"{summary['corr_now']['value'] - summary['corr_oct30']['value']:+.2f} since Oct 30", delta_color="inverse",
                help="On average, how much S&P 500 stocks moved together over the last 60 trading days (0 = "
                     "independently, 1 = in lockstep). A big rise is a classic sign of stress: investors sell everything at once.")
    c[3].metric("Filing tone change, lowest (z)", f"{summary['tone_min']['value']:.2f}",
                help="How sharply the tone of companies' own reports turned negative, scored by the FinBERT AI model "
                     "on 50 big companies' latest quarterly filings (MD&A section). A z-score of -2 or lower is an "
                     "unusually sharp turn negative compared with the past year. It first reached -2 on "
                     f"{summary['first_tone']['date']}.")

    # ---------------- explorer
    st.subheader("Explore any feature")
    a, b = st.columns([2, 1])
    key = a.selectbox("Feature", list(FEATURES), format_func=lambda k: FEATURES[k][0],
                      help="Choose which measure to plot. A plain-language description appears below.")
    win = b.selectbox("Window", list(WINDOWS),
                      help="How far back the chart goes. The Oct to Nov 2026 window marks November's news events; "
                           "longer windows mark the major events from the table further down.")
    st.info(f"**{FEATURES[key][0]}:** {FEATURES[key][3]}")
    full_width(st.plotly_chart, _feature_chart(daily, episodes, events, news, key, WINDOWS[win]))
    st.caption("Red bands: labeled stress episodes. Green marks along the bottom: days the network alarm was on. "
               "Grey dotted lines and triangles: events (hover them). Red dashed line: danger level for this feature. "
               "The VIX value for the last day may repeat the day before until FRED publishes it.")

    # ---------------- sectors and news
    st.subheader("Which sectors took the hit in November 2026")
    sec = sectors.copy()
    sec.insert(0, "Sector", [SECTOR_NAMES.get(i, i) for i in sec.index])
    sec.index.name = "ETF"
    sec = sec.reset_index()
    cols = list(sec.columns)
    helps = ["The ticker of the fund that holds that sector's S&P 500 stocks (for example XLK = technology).",
             "A group of companies in the same industry.",
             "% change on Nov 5, the AI-stock selloff two days after the midterm elections.",
             "Total % change over the seven-day losing streak (Nov 12 close to Nov 20 close).",
             "% change on Nov 23, the rebound day when Nvidia reinstated its CEO.",
             "Total % change for November so far (through the last day in the data)."]
    cfg = {cols[0]: st.column_config.TextColumn(cols[0], help=helps[0]),
           cols[1]: st.column_config.TextColumn(cols[1], help=helps[1])}
    for col, h in zip(cols[2:], helps[2:]):
        sec[col] = sec[col] * 100
        cfg[col] = st.column_config.NumberColumn(col, help=h, format="%.1f%%")
    full_width(st.dataframe, sec.sort_values(cols[3]), hide_index=True, column_config=cfg)

    if news is not None:
        st.subheader("What happened in November 2026")
        nw = news.copy()
        full_width(st.dataframe, nw, hide_index=True, column_config={
            "date": st.column_config.DateColumn("Date", help="The trading day.", format="MMM D"),
            "topic": st.column_config.TextColumn("Topic", help="What kind of news it was."),
            "what": st.column_config.TextColumn("What happened", help="A one-line summary of the news, written from the linked source.", width="large"),
            "source": st.column_config.LinkColumn("Source", help="Where the information comes from; click to open it."),
        })

    # ---------------- events
    st.subheader("Major events and how the market reacted, 2008 to 2026")
    st.write("Elections, government shutdowns, tariffs, wars and other news events. Outside 2008, elections moved "
             "stocks less on the first trading day than policy shocks such as the 2011 downgrade, Brexit and the "
             "2025 tariffs. The 2026 midterms were a rally on day 0, followed a day later by the AI selloff.")
    ev = events.copy()
    ev["event"] = ev["event"] + ev["date_checked"].astype(str).str.lower().ne("true").map({True: " *", False: ""})
    for col in ["day0_ret", "ret_5d", "ret_20d"]:
        ev[col] = ev[col] * 100
    ev["network_alert_prior_10d"] = _bool(ev["network_alert_prior_10d"]).map({True: "Yes", False: "No"})
    ev = ev[["date", "category", "event", "day0_ret", "ret_5d", "ret_20d", "vix_before", "vix_max_20d",
             "corr_chg_20d", "network_alert_prior_10d", "stress_episode_followed"]]
    full_width(st.dataframe, ev, hide_index=True, column_config={
        "date": st.column_config.DateColumn("Day 0", format="MMM D, YYYY", help="The first trading day the market could react to the event (the day after an election, for example)."),
        "category": st.column_config.TextColumn("Type", help="Election, fiscal (government budget or debt), trade (tariffs) or geopolitics (wars, Brexit)."),
        "event": st.column_config.TextColumn("Event", help="What happened. * = date from memory, not yet checked against a source.", width="medium"),
        "day0_ret": st.column_config.NumberColumn("SPY day 0", format="%.1f%%", help="% change in SPY (the S&P 500 fund) on day 0."),
        "ret_5d": st.column_config.NumberColumn("5 days", format="%.1f%%", help="% change in SPY from the close before the event to 5 trading days later (about a week)."),
        "ret_20d": st.column_config.NumberColumn("20 days", format="%.1f%%", help="% change in SPY from the close before the event to 20 trading days later (about a month). Blank if fewer than 20 days of data exist."),
        "vix_before": st.column_config.NumberColumn("VIX before", format="%.1f", help="The VIX ('fear index') at the close before the event. Under 20 is calm."),
        "vix_max_20d": st.column_config.NumberColumn("VIX max, 20 days", format="%.1f", help="The highest VIX close in the 20 trading days starting on day 0. A big jump from 'VIX before' means the event scared the market."),
        "corr_chg_20d": st.column_config.NumberColumn("Correlation change", format="%+.2f", help="How much average stock correlation rose (+) or fell (-) over the next 20 trading days. A rise means stocks started moving together, a stress sign."),
        "network_alert_prior_10d": st.column_config.TextColumn("Alarm on before", help="Was our network alarm already on in the 10 trading days before the event? Yes means the market's structure already looked stressed going in."),
        "stress_episode_followed": st.column_config.TextColumn("Stress episode nearby", help="A labeled stress episode that started between 30 days before and 60 days after the event, if any."),
    })
    st.caption("* Date from memory, not yet checked against a source.")

    # ---------------- spikes
    st.subheader("Biggest spikes, 2006 to 2026")
    kind = st.selectbox("Show", list(spikes.kind.unique()),
                        help="Biggest one-day drops or gains in SPY, biggest one-day VIX jumps, or the fastest rises "
                             "in how much stocks move together.")
    sp = spikes[spikes.kind.eq(kind)].copy()
    corr = kind.startswith("Correlation")
    if not corr:
        sp["value"] = sp["value"] * 100
    sp["network_alert"] = _bool(sp["network_alert"]).map({True: "Yes", False: "No"})
    sp["context"] = sp["context"].fillna("No match in our event list")
    full_width(st.dataframe, sp[["date", "value", "network_alert", "context"]], hide_index=True, column_config={
        "date": st.column_config.DateColumn("Date", format="MMM D, YYYY", help="The trading day."),
        "value": st.column_config.NumberColumn("Move", format="%+.2f" if corr else "%+.1f%%",
                                               help="For SPY and VIX: the % change that day. For correlation surges: how much average correlation rose over 20 trading days (0 to 1 scale)."),
        "network_alert": st.column_config.TextColumn("Network alarm on", help="Was our network alarm on that day?"),
        "context": st.column_config.TextColumn("Event or episode", help="The event from our list within 3 days, or the stress episode the day fell in."),
    })

    with st.expander("Notes and caveats"):
        st.markdown(
            "* The stress line is 21-day volatility of at least 25% (team rule). The official episode label uses a "
            "centered window, so a November 2026 episode can only be confirmed once about 10 more trading days of data exist.\n"
            "* FRED may not have published the VIX for the most recent day when the data was pulled; that day then repeats the day before.\n"
            "* The network features update weekly; each value uses only data up to its own date.\n"
            "* Filing tone changes only when new 10-K or 10-Q reports arrive.\n"
            "* One alarm firing before a crash is a single case, not proof that it predicts. In the 2007 to 2025 "
            "backtest the network alarm flagged 8 of 13 episodes early.")
