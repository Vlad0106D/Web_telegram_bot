"""Research-only causal feature contract. No production writes."""
from datetime import timedelta
from math import isfinite

TF = {"H1": 1, "H4": 4, "D1": 24, "W1": 168}

def closed_context(rows, tf, as_of):
    return [r for r in rows if r["ts"] + timedelta(hours=TF[tf]) <= as_of
            and (r.get("meta_json") or {}).get("candle_confirmed") is not False]

def derivative_asof(value, observed_at, as_of, max_age=timedelta(hours=1)):
    """Require actual observation timestamp, not scheduled funding settlement."""
    try:
        value=float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if observed_at is None or not isfinite(value):
        return None
    age = as_of - observed_at
    return float(value) if timedelta(0) <= age <= max_age else None

def adx(rows, n=14):
    """Wilder ADX, using only supplied closed candles; None during warmup."""
    if n < 2:
        raise ValueError("n must be >= 2")
    tr, plus, minus = [], [], []
    for a,b in zip(rows, rows[1:]):
        up, down = b["high"]-a["high"], a["low"]-b["low"]
        tr.append(max(b["high"]-b["low"], abs(b["high"]-a["close"]), abs(b["low"]-a["close"])))
        plus.append(up if up>down and up>0 else 0)
        minus.append(down if down>up and down>0 else 0)
    if len(tr)<2*n-1:
        return None
    t,p,m = sum(tr[:n]),sum(plus[:n]),sum(minus[:n])
    dx=[]
    for i in range(n-1,len(tr)):
        if i>=n:
            t,p,m=t-t/n+tr[i],p-p/n+plus[i],m-m/n+minus[i]
        dx.append(100*abs(p-m)/(p+m) if t>0 and p+m>0 else 0.0)
    result=sum(dx[:n])/n
    for d in dx[n:]:
        result=(result*(n-1)+d)/n
    return result

def research_features(rows, as_of):
    """Identical input contract for replay and live; exclude unverified scores."""
    bars=sorted(closed_context(rows,"H1",as_of),key=lambda r:r["ts"])
    if len({r["ts"] for r in bars})!=len(bars):
        raise ValueError("duplicate candles")
    if any(b["ts"]-a["ts"]!=timedelta(hours=1) for a,b in zip(bars,bars[1:])):
        raise ValueError("missing candles")
    metrics={"funding_rate":None,"open_interest":None}
    # Search by actual availability, not candle association.
    candidates=sorted((r.get("meta_json") or {} for r in bars),
                      key=_collection_order,reverse=True)
    for meta in candidates:
        values=observed_metrics(meta,as_of)
        for key in metrics:
            if metrics[key] is None and values[key] is not None:
                metrics[key]=values[key]
        if all(v is not None for v in metrics.values()):
            break
    return {"adx":adx(bars), **metrics, "deriv_score":None, "action_score":None}

# Legacy outcome-trained scores are not admissible until independently
# reconstructed and validated. Never silently substitute a new score.
RESEARCH_CONTRACT_VERSION = "ml_causal_v1"
QUARANTINED_FEATURES = frozenset({
    "deriv_score", "action_score", "action_long_score", "action_short_score",
    "bias", "entry_score", "edge_score"
})

def validate_feature_columns(columns):
    forbidden = QUARANTINED_FEATURES.intersection(columns)
    if forbidden:
        raise ValueError("Unverified legacy features: " + ", ".join(sorted(forbidden)))

def research_quality(rows, as_of):
    bars=closed_context(rows,"H1",as_of)
    return {"contract":RESEARCH_CONTRACT_VERSION,
            "legacy_confirmation_unknown":sum(
                (r.get("meta_json") or {}).get("candle_confirmed") is None for r in bars),
            "confirmed":sum(
                (r.get("meta_json") or {}).get("candle_confirmed") is True for r in bars),
            "quarantined":sorted(QUARANTINED_FEATURES)}


def observed_metrics(meta, as_of, max_age=timedelta(hours=2)):
    """Use collection time AND exchange OI timestamp; funding time is settlement."""
    from datetime import datetime, timezone
    def stamp(v):
        try:
            return datetime.fromtimestamp(float(v)/1000, tz=timezone.utc)
        except (TypeError, ValueError, OverflowError, OSError):
            return None
    fetched=stamp(meta.get("metrics_fetched_at_ms"))
    oi=meta.get("open_interest") or {}
    funding=meta.get("funding") or {}
    observed=stamp(oi.get("oi_ts_ms"))
    if fetched is None or fetched>as_of or as_of-fetched>max_age:
        return {"funding_rate":None,"open_interest":None}
    return {"funding_rate":derivative_asof(funding.get("funding_rate"),fetched,as_of,max_age),
            "open_interest":derivative_asof(oi.get("open_interest"),observed,as_of,max_age)
            if observed is not None and observed<=fetched else None}

def _collection_order(meta):
    try:
        value=float(meta.get("metrics_fetched_at_ms"))
        return value if isfinite(value) else -1
    except (TypeError, ValueError, OverflowError):
        return -1

def load_research_features(conn, as_of):
    """Single read-only entry point for both historical and live research.
    Caller supplies a psycopg connection with dict_row.
    """
    rows=conn.execute("""SELECT ts,open,high,low,close,volume,meta_json
        FROM mm_snapshots WHERE symbol='BTC-USDT' AND tf='H1'
        AND ts <= %s - interval '1 hour' ORDER BY ts""",(as_of,)).fetchall()
    return research_features(rows,as_of)

def causal_derivative_features(rows, as_of):
    """Outcome-independent replacement inputs; preserve original scores separately."""
    bars=sorted(closed_context(rows,"H1",as_of),key=lambda r:r["ts"])
    def latest(cutoff):
        candidates=sorted((r.get("meta_json") or {} for r in bars
                           if r["ts"]+timedelta(hours=1)<=cutoff),
                          key=_collection_order,reverse=True)
        for meta in candidates:
            v=observed_metrics(meta,cutoff)
            if v["open_interest"] is not None:
                return v["open_interest"]
        return None
    oi=latest(as_of)
    prev=latest(as_of-timedelta(hours=1))
    return {"oi_delta":oi-prev if oi is not None and prev is not None else None,
            "oi_change_pct":100*(oi/prev-1) if oi is not None and prev and prev>0 else None}

def archived_live_scores(conn, as_of):
    """Archive-only original scores, with actual availability; never use replay rows."""
    return conn.execute("""SELECT f.event_ts,f.available_ts,f.feature_set_version,
        f.deriv_score,f.action_long_score,f.action_short_score,f.bias
        FROM mm_features f JOIN mm_snapshots s ON s.id=f.snapshot_id
        WHERE s.symbol='BTC-USDT' AND s.tf='H1' AND f.origin='live'
        AND f.feature_set_version='market_context_v7'
        AND f.available_ts<=%s AND f.bar_closed_at<=%s
        ORDER BY f.event_ts DESC,f.available_ts DESC LIMIT 1""",(as_of,as_of)).fetchone()
