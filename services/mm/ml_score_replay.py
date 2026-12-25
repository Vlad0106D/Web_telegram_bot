"""Read-only research scores; never overwrite legacy scenario history."""
from collections import defaultdict
from datetime import timedelta
from services.mm.ml_data_contract import closed_context, observed_metrics, _collection_order
from services.mm.scenario_replay import _bucket, _quantile, _score_from_stats
from services.mm.scenario_engine import build_scenario
from services.mm.zone_engine import Candle, replay_zone_states

def reconstruct_scores(rows, as_of, context=None):
    bars=sorted(closed_context(rows,"H1",as_of),key=lambda r:r["ts"])
    if not bars:
        return []
    candles=[Candle(r["ts"],float(r["open"]),float(r["high"]),float(r["low"]),float(r["close"])) for r in bars]
    zones=replay_zone_states(candles,symbol="BTC-USDT",tf="H1")
    funding_history=[]; delta_history=[]; buckets=[]; observations=defaultdict(list)
    previous_oi=None; result=[]
    for i,r in enumerate(bars):
        cutoff=r["ts"]+timedelta(hours=1)
        metrics={"funding_rate":None,"open_interest":None}
        for old in sorted(bars[max(0,i-4):i+1],key=lambda x:_collection_order(x.get("meta_json") or {}),reverse=True):
            values=observed_metrics(old.get("meta_json") or {},cutoff)
            for k in metrics:
                if metrics[k] is None: metrics[k]=values[k]
        funding=metrics["funding_rate"]; oi=metrics["open_interest"]
        delta=oi-previous_oi if oi is not None and previous_oi is not None else None
        previous_oi=oi
        if funding is not None: funding_history.append(funding)
        if delta is not None: delta_history.append(delta)
        fw=funding_history[-1200:]; dw=delta_history[-1200:]
        bucket=(_bucket(funding,_quantile(fw,.33),_quantile(fw,.66),"funding"),
                _bucket(delta,_quantile(dw,.33),_quantile(dw,.66),"oi_delta"))
        buckets.append(bucket)
        if i>=4:
            base=i-4; price=float(bars[base]["close"]); path=bars[base+1:i+1]
            observations[buckets[base]].append({"ret":float(r["close"])/price-1,
                "mfe":max(float(x["high"]) for x in path)/price-1,
                "mae":min(float(x["low"]) for x in path)/price-1})
        score=_score_from_stats(bucket,observations)
        active,events=zones[r["ts"]]
        scenario=build_scenario(symbol="BTC-USDT",tf="H1",ts=r["ts"],price=float(r["close"]),
            zones=active,events=events,deriv_note="ML causal replay",deriv_score=score)
        if context is not None:
            from services.mm.validation_replay import enrich_historical_action
            causal_context=dict(context)
            causal_context["events"]={tf:[e for e in events if e.get("created_at") is not None and e["created_at"]<=cutoff] for tf,events in context["events"].items()}
            enrich_historical_action(scenario,causal_context)
        result.append({"event_ts":r["ts"],"available_ts":cutoff,"ml_deriv_score":score,"funding_rate":funding,"open_interest":oi,"oi_delta":delta,
            "mm_action_event":scenario.action_event if context is not None else None,
            "mm_range_state":(context.get("ranges",{}).get("H1",{}).get(r["ts"]) or {}).get("state") if context is not None else None,
            "ml_action_long_score":scenario.action_long_score if context is not None else None,
            "ml_action_short_score":scenario.action_short_score if context is not None else None})
    return result

def load_reconstructed_scores(conn, as_of):
    from services.mm.validation_replay import _load_replay_context
    rows=conn.execute("""SELECT ts,open,high,low,close,meta_json FROM mm_snapshots
        WHERE symbol='BTC-USDT' AND tf='H1' AND ts<=%s-interval '1 hour'
        ORDER BY ts""",(as_of,)).fetchall()
    context=_load_replay_context(conn)
    stamps={r["id"]:r["created_at"] for r in conn.execute("SELECT id,created_at FROM mm_market_events WHERE symbol=\x27BTC-USDT\x27").fetchall()}
    for events in context["events"].values():
        for event in events: event["created_at"]=stamps.get(event["id"])
    return reconstruct_scores(rows,as_of,context)
