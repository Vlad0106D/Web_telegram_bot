import json
from pathlib import Path
from datetime import datetime,timedelta
from services.mm.ml_score_replay import reconstruct_scores
from services.mm.validation_replay import replay_range_states
from services.mm.zone_engine import Candle,replay_zone_states

def test_full_neon_history():
    root=Path(__file__).parent/"fixtures/ml01_full"
    def load(prefix):
        rows=[r for p in sorted(root.glob(prefix+"_*.json")) for r in json.loads(p.read_text())]
        for r in rows:
            r["ts"]=datetime.fromisoformat(r["ts"].replace("Z","+00:00"))
        return sorted(rows,key=lambda r:(r["ts"],int(r.get("id",0))))
    snapshots={tf:load(tf.lower()) for tf in ("H1","H4","D1")}
    assert [len(snapshots[tf]) for tf in ("H1","H4","D1")]==[8197,2050,343]
    events=load("events")
    stamps={str(r["id"]):datetime.fromisoformat(r["created_at"].replace("Z","+00:00")) for r in json.loads((root/"availability.json").read_text())}
    assert {str(r['id']) for r in events} <= stamps.keys()
    for r in events: r["created_at"]=stamps[str(r["id"])]
    assert len(events)==11133
    assert len({r["id"] for r in events})==len(events)
    for rows in snapshots.values():
        for r in rows:
            for k in ("open","high","low","close"): r[k]=float(r[k])
    for r in events:
        for k in ("level","confidence"):
            if r.get(k) is not None: r[k]=float(r[k])
    context={"events":{tf:[r for r in events if r["tf"]==tf] for tf in snapshots},
             "snapshots":snapshots,
             "timestamps":{tf:[r["ts"] for r in snapshots[tf]] for tf in ("H4","D1")},
             "zones":{tf:replay_zone_states([Candle(r["ts"],r["open"],r["high"],r["low"],r["close"]) for r in snapshots[tf]],symbol="BTC-USDT",tf=tf) for tf in ("H4","D1")},
             "ranges":{tf:replay_range_states(rows,tf=tf) for tf,rows in snapshots.items()}}
    rows=snapshots["H1"]
    assert all(b["ts"]-a["ts"]==timedelta(hours=1) for a,b in zip(rows,rows[1:]))
    result=reconstruct_scores(rows,rows[-1]["ts"]+timedelta(hours=1),context)
    assert len(result)==8197
    for key in ("ml_deriv_score","ml_action_long_score","ml_action_short_score"):
        values=[r[key] for r in result if r[key] is not None]
        assert len(values)>7000
        assert min(values)>=0 and max(values)<=100 and len(set(values))>1
        print(key,len(values),min(values),max(values),sum(values)/len(values))
    assert result[:1000]==reconstruct_scores(rows[:1000],rows[999]["ts"]+timedelta(hours=1),context)

    from services.mm.ml_training_inputs import training_matrix,FEATURE_COLUMNS
    X=training_matrix(result)
    assert len(X)==8197
    for j,k in enumerate(FEATURE_COLUMNS):
        assert all(x[j]==r[k] for x,r in zip(X,result))
        assert sum(x[j] is not None for x in X)>7000
    # Delaying every event beyond the cutoff must equal having no events.
    cutoff=rows[99]["ts"]+timedelta(hours=1)
    delayed=dict(context,events={tf:[dict(e,created_at=cutoff+timedelta(days=1)) for e in es] for tf,es in context["events"].items()})
    empty=dict(context,events={tf:[] for tf in context["events"]})
    assert reconstruct_scores(rows[:100],cutoff,delayed)==reconstruct_scores(rows[:100],cutoff,empty)

    from services.mm.ml_dataset import build_dataset,supervised_matrix,HORIZONS,COLUMNS
    weekly=load("w1")
    assert len(weekly)==51
    cutoff=rows[-1]["ts"]+timedelta(hours=1)
    dataset=build_dataset(rows,result,cutoff,dict(snapshots,W1=weekly))
    assert len(dataset)==8197
    for h in HORIZONS:
        matrix=supervised_matrix(dataset,h,cutoff)
        assert len(matrix["X"])==8197-h
        assert all(len(x)==len(COLUMNS) for x in matrix["X"])
    early=rows[999]["ts"]+timedelta(hours=1)
    prefix=build_dataset(rows[:1000],result[:1000],early,dict(snapshots,W1=weekly))
    assert [r["features"] for r in prefix]==[r["features"] for r in dataset[:1000]]
