import pandas as pd, numpy as np, json
"""November 2026 stress check and political event study (Rishi, Week 8).

Reads the refreshed data in data/processed and writes CSV/JSON tables to
notebooks/outputs/rishi_week8/. Run from the repo root after
`python scripts/refresh_data.py`:  python scripts/nov2026_event_study.py
Event dates marked date_checked=False are from memory and not yet verified.
"""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
P=str(ROOT/"data"/"processed")+"/"; O=str(ROOT/"notebooks"/"outputs"/"rishi_week8")+"/"
import os; os.makedirs(O,exist_ok=True)
d=pd.read_parquet(P+'daily_panel.parquet'); a=pd.read_parquet(P+'features/anomaly_network_daily.parquet')
l=pd.read_parquet(P+'stress_labels_daily.parquet'); sm=pd.read_parquet(P+'features/sec_sentiment_market_daily.parquet')
ep=pd.read_csv(P+'stress_periods.csv',parse_dates=['start','end','start_trailing'])
x=d[['SPY','SPY_ret','VIXCLS','STLFSI4','BAMLH0A0HYM2','T10Y2Y','avg_corr_60d','absorption_250d']].copy()
x=x[x.SPY.notna()]
x['vol21']=x.SPY_ret.rolling(21).std()*np.sqrt(252)
x=x.join(a[['z_composite','z_avg_corr','z_absorption','z_avg_corr_chg','alert','if_flag']]).join(l[['stress','episode_id']]).join(sm[['mdna_sentiment','mdna_tone_change','risk_sentiment','risk_negative_share']])
for c in ['mdna_tone_change','mdna_sentiment','risk_sentiment']:
    s=x[c]; x[c+'_z']=(s-s.rolling(252,min_periods=120).mean().shift(1))/s.rolling(252,min_periods=120).std().shift(1)
x=x.loc['2006-01-01':]
# FRED values carried forward when not yet published: mark
x['vix_is_carry']=(x.VIXCLS.diff()==0)&(x.SPY_ret.abs()>0.01)
x.round(5).to_csv(O+'daily.csv')

# ---- political / policy events: day0 = first trading day that reflects the news
EV=[("2008-11-05","Election","2008 presidential election (Obama)",True),
("2010-11-03","Election","2010 midterms (GOP wins House)",True),
("2011-08-08","Fiscal","S&P downgrades U.S. credit rating (announced Fri Aug 5)",True),
("2012-11-07","Election","2012 presidential election (Obama re-elected)",True),
("2013-10-01","Fiscal","Federal government shutdown begins",True),
("2014-11-05","Election","2014 midterms (GOP wins Senate)",True),
("2016-06-24","Geopolitics","Brexit referendum result",True),
("2016-11-09","Election","2016 presidential election (Trump)",True),
("2018-03-22","Trade","Section 301 tariffs on China announced",False),
("2018-11-07","Election","2018 midterms (Democrats win House)",True),
("2019-05-06","Trade","Tariff escalation on China (announced Sun May 5)",False),
("2020-11-04","Election","2020 presidential election (Biden)",True),
("2022-02-24","Geopolitics","Russia invades Ukraine",True),
("2022-11-09","Election","2022 midterms (GOP narrowly wins House)",True),
("2024-11-06","Election","2024 presidential election (Trump)",True),
("2025-04-03","Trade","'Liberation Day' tariffs (announced Apr 2 after close)",True),
("2025-10-01","Fiscal","Federal government shutdown begins",False),
("2026-03-02","Geopolitics","U.S.-Israel strikes on Iran begin (Sat Feb 28)",True),
("2026-11-04","Election","2026 midterms (Democrats win House and Senate)",True)]
idx=x.index
def at(date,k):
    i=idx.searchsorted(pd.Timestamp(date)); j=i+k
    return idx[j] if 0<=j<len(idx) else None
rows=[]
for date,cat,name,sure in EV:
    t0=at(date,0); tb=at(date,-1)
    def ret(k):
        t=at(date,k-1); return None if t is None or t>idx[-1] else x.SPY[t]/x.SPY[tb]-1
    def avail(k): return at(date,k-1) is not None
    t5=at(date,4); t20=at(date,19)
    prior=x.alert.loc[at(date,-10):tb].max()
    ep_near=ep[(ep.start>=pd.Timestamp(date)-pd.Timedelta(days=30))&(ep.start<=pd.Timestamp(date)+pd.Timedelta(days=60))]
    rows.append(dict(date=t0.date().isoformat(),category=cat,event=name,date_checked=sure,
      day0_ret=x.SPY_ret[t0], ret_5d=ret(5) if avail(5) else None, ret_20d=ret(20) if avail(20) else None,
      vix_before=x.VIXCLS[tb], vix_max_20d=x.VIXCLS.loc[t0:t20].max() if t20 is not None else x.VIXCLS.loc[t0:].max(),
      corr_chg_20d=(x.avg_corr_60d[t20]-x.avg_corr_60d[tb]) if t20 is not None else (x.avg_corr_60d.iloc[-1]-x.avg_corr_60d[tb]),
      network_alert_prior_10d=bool(prior), network_alert_day0=bool(x.alert[t0]),
      stress_episode_followed=("; ".join(ep_near.name) if len(ep_near) else ""),
      window_complete=t20 is not None))
ev=pd.DataFrame(rows); ev.to_csv(O+'events.csv',index=False)

# ---- spikes
r=x.SPY_ret
evd={pd.Timestamp(e[0]):e[2] for e in EV}
def label(t):
    for e,n in evd.items():
        if abs((t-e).days)<=3: return n
    m=ep[(ep.start-pd.Timedelta(days=5)<=t)&(t<=ep.end+pd.Timedelta(days=5))]
    return ("during: "+m.name.iloc[0]) if len(m) else ""
dn=r.nsmallest(20); up=r.nlargest(10)
vj=(x.VIXCLS/x.VIXCLS.shift(1)-1)[~x.vix_is_carry].nlargest(15)
cj=(x.avg_corr_60d-x.avg_corr_60d.shift(20)).nlargest(200)
# keep one per 40-day cluster
keep=[]; 
for t,v in cj.items():
    if all(abs((t-k).days)>60 for k,_ in keep): keep.append((t,v))
    if len(keep)==12: break
sp=[]
for kind,ser in [("SPY worst days",dn),("SPY best days",up),("VIX one-day jumps",vj)]:
    for t,v in ser.items(): sp.append(dict(kind=kind,date=t.date().isoformat(),value=v,network_alert=bool(x.alert.get(t,0)),context=label(t)))
for t,v in keep: sp.append(dict(kind="Correlation surges (20-day rise)",date=t.date().isoformat(),value=v,network_alert=bool(x.alert.get(t,0)),context=label(t)))
pd.DataFrame(sp).to_csv(O+'spikes.csv',index=False)

# ---- Oct-Nov 2026 detail with sectors
sec=[c for c in d if c.endswith('_ret') and c!='SPY_ret']
nd=x.loc['2026-10-01':].join(d[sec])
nd.round(5).to_csv(O+'novdec.csv')
mo={}
for name,(s,e) in {"Nov 5 (AI selloff)":("2026-11-05","2026-11-05"),"Nov 13-20 (7-day slide)":("2026-11-13","2026-11-20"),"Nov 23 (Huang returns)":("2026-11-23","2026-11-23"),"Nov 2-23 (month so far)":("2026-11-02","2026-11-23")}.items():
    mo[name]=((1+d[sec].loc[s:e]).prod()-1).to_dict()
pd.DataFrame(mo).rename(index=lambda c:c.replace('_ret','')).to_csv(O+'sectors.csv')
print(ev.round(3).to_string()); print(pd.DataFrame(sp).round(3).to_string())
print(x.loc['2026-10-20':,['mdna_sentiment','mdna_tone_change','mdna_tone_change_z','risk_sentiment','risk_sentiment_z']].iloc[::3].round(3))

# ================= export JSON files with their code =================
import math
CODE=open(__file__).read()
def clean(df):
    df=df.reset_index() if not isinstance(df.index,pd.RangeIndex) else df
    out=[]
    for r in df.to_dict('records'):
        o={}
        for k,v in r.items():
            if isinstance(v,pd.Timestamp): v=v.date().isoformat()
            if isinstance(v,(float,np.floating)):
                v=None if (v is None or math.isnan(v)) else round(float(v),5)
            if isinstance(v,(np.integer,)): v=int(v)
            if isinstance(v,(np.bool_,)): v=bool(v)
            o[str(k)]=v
        out.append(o)
    return out
META=[{"label":"analyze.py","value":CODE,"type":"code","lang":"python"},
      {"label":"Input","value":"Rishi's data/processed files from the Nov 23, 2026 refresh: daily_panel, returns_market, stress_labels_daily, stress_periods, features/anomaly_network_daily, features/sec_sentiment_market_daily"}]
def dump(name,rows,extra=None):
    json.dump({"rows":rows,"meta":META+(extra or [])},open(O+name+'.json','w'))

daily=x.copy(); daily.index.name='date'
cols=['SPY','SPY_ret','vol21','VIXCLS','STLFSI4','BAMLH0A0HYM2','T10Y2Y','avg_corr_60d','absorption_250d','z_composite','alert','stress','episode_id','mdna_sentiment','mdna_tone_change_z','risk_sentiment','vix_is_carry']
dump('daily',clean(daily[cols]))
dump('events',clean(ev))
dump('spikes',clean(pd.DataFrame(sp)))
secdf=pd.DataFrame(mo); secdf.index=[i.replace('_ret','') for i in secdf.index]
names={"XLK":"Technology","XLI":"Industrials","XLY":"Consumer discretionary","XLE":"Energy","XLB":"Materials","XLF":"Financials","XLV":"Health care","XLU":"Utilities","XLP":"Consumer staples"}
secdf.insert(0,'sector',[names[i] for i in secdf.index]); secdf.index.name='etf'
secdf.columns=['sector','nov5','nov13_20','nov23','nov2_23']
dump('sectors',clean(secdf.sort_values('nov13_20')))
# episodes for shading
dump('episodes',clean(ep[['episode_id','name','start','end']]))
# summary numbers
L=x.index[-1]
hi=x.SPY.loc['2026-09-01':].idxmax(); lo=x.SPY.loc['2026-11-01':].idxmin()
first_alert=x.loc['2026-10-15':][x.loc['2026-10-15':].alert==1].index[0]
first_vix25=x.loc['2026-10-15':][x.loc['2026-10-15':].VIXCLS>25].index[0]
first_vol25=x.loc['2026-10-15':][x.loc['2026-10-15':].vol21>=0.25].index[0]
first_tone=x.loc['2026-10-15':][x.loc['2026-10-15':].mdna_tone_change_z<=-2].index[0]
real=x[~x.vix_is_carry]
summ=[
 dict(metric="spy_drawdown",label="S&P 500 (SPY) peak to low",value=x.SPY[lo]/x.SPY[hi]-1,date=lo.date().isoformat(),note=f"{hi.date()} high to {lo.date()} low"),
 dict(metric="spy_week",label="SPY, Nov 13 to Nov 20 (7-day slide)",value=x.SPY['2026-11-20']/x.SPY['2026-11-12']-1,date="2026-11-20",note="close Nov 12 to close Nov 20"),
 dict(metric="spy_nov23",label="SPY on Nov 23",value=x.SPY_ret['2026-11-23'],date="2026-11-23",note="Huang reinstated"),
 dict(metric="vix_peak",label="VIX peak",value=real.VIXCLS.loc['2026-10-01':].max(),date=real.VIXCLS.loc['2026-10-01':].idxmax().date().isoformat(),note="FRED VIXCLS, carried-forward days excluded"),
 dict(metric="vol21_last",label="21-day volatility, latest",value=x.vol21[L],date=L.date().isoformat(),note="stress line is 25%"),
 dict(metric="first_alert",label="Network alarm first on",value=None,date=first_alert.date().isoformat(),note="weekly network update as of that close"),
 dict(metric="first_vix25",label="VIX first above 25",value=None,date=first_vix25.date().isoformat(),note=""),
 dict(metric="first_vol25",label="21-day volatility first at 25%",value=None,date=first_vol25.date().isoformat(),note="trailing window"),
 dict(metric="first_tone",label="Filing tone drop first (MD&A z <= -2)",value=None,date=first_tone.date().isoformat(),note="50-firm 10-K/10-Q MD&A tone change"),
 dict(metric="tone_min",label="Lowest MD&A tone-change z in Nov",value=x.mdna_tone_change_z.loc['2026-11-01':].min(),date=x.mdna_tone_change_z.loc['2026-11-01':].idxmin().date().isoformat(),note=""),
 dict(metric="corr_now",label="Avg stock correlation (60-day), latest",value=x.avg_corr_60d[L],date=L.date().isoformat(),note=f"was {x.avg_corr_60d['2026-10-30']:.2f} on Oct 30"),
 dict(metric="corr_oct30",label="Avg stock correlation, Oct 30",value=x.avg_corr_60d['2026-10-30'],date="2026-10-30",note=""),
 dict(metric="last_date",label="Data ends",value=None,date=L.date().isoformat(),note=""),
]
dump('summary',clean(pd.DataFrame(summ)))
print(pd.DataFrame(summ).to_string())
