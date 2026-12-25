from datetime import datetime, timedelta, timezone
from services.mm.ml_data_contract import adx, closed_context, derivative_asof, research_features

T=datetime(2026,1,1,tzinfo=timezone.utc)
def bars(n):
    return [dict(ts=T+timedelta(hours=i),high=102+i,low=100+i,close=101+i) for i in range(n)]

def test_adx():
    assert adx(bars(27)) is None
    assert adx(bars(28)) == 100
    flat=[dict(high=1,low=1,close=1) for _ in range(40)]
    assert adx(flat)==0

def test_asof():
    cutoff=T+timedelta(hours=30)
    assert research_features(bars(30),cutoff)==research_features(bars(60),cutoff)
    assert len(closed_context(bars(10),"H4",T+timedelta(hours=4)))==1
    assert derivative_asof(1,cutoff+timedelta(seconds=1),cutoff) is None
    assert derivative_asof(1,None,cutoff) is None
    assert derivative_asof(1,cutoff,cutoff)==1
    assert derivative_asof(1,cutoff-timedelta(hours=2),cutoff) is None

def test_late_metrics():
    cutoff=T+timedelta(hours=30)
    rows=bars(30)
    def meta(t,oi):
        ms=t.timestamp()*1000
        return {"metrics_fetched_at_ms":ms,"open_interest":{"oi_ts_ms":ms,"open_interest":oi},
                "funding":{"funding_rate":.001,"funding_time_ms":ms+86400000}}
    rows[-1]["meta_json"]=meta(cutoff+timedelta(minutes=59),999)
    rows[-2]["meta_json"]=meta(cutoff-timedelta(minutes=1),123)
    result=research_features(rows,cutoff)
    assert result["open_interest"]==123
    assert result["funding_rate"]==.001
    assert result["deriv_score"] is None

def test_shared_database_entry():
    from services.mm.ml_data_contract import load_research_features
    class Conn:
        def execute(self,sql,params):
            assert "SELECT" in sql and "interval '1 hour'" in sql
            assert params==(T+timedelta(hours=30),)
            return self
        def fetchall(self):
            return bars(30)
    cutoff=T+timedelta(hours=30)
    assert load_research_features(Conn(),cutoff)==research_features(bars(60),cutoff)

def test_malformed_metrics():
    rows=bars(30)
    rows[-1]["meta_json"]={"metrics_fetched_at_ms":"invalid"}
    assert research_features(rows,T+timedelta(hours=30))["open_interest"] is None

def test_real_neon_history():
    import json
    from pathlib import Path
    from services.mm.ml_data_contract import observed_metrics
    rows=json.loads((Path(__file__).parent/"fixtures/ml01_neon_history.json").read_text())
    for row in rows:
        row["ts"]=datetime.fromisoformat(row["ts"].replace("Z","+00:00"))
    for i in range(28,len(rows)):
        cutoff=rows[i]["ts"]+timedelta(hours=1)
        result=research_features(rows,cutoff)
        assert result==research_features(rows[:i+1],cutoff)
        assert 0<=result["adx"]<=100
        assert observed_metrics(rows[i]["meta_json"],cutoff)["open_interest"] is None
        assert result["open_interest"] is not None
        assert result["funding_rate"] is not None

def test_audit_gate():
    import pytest
    from services.mm.ml_data_contract import validate_feature_columns, research_quality
    for name in ("deriv_score","action_long_score","action_short_score","bias"):
        with pytest.raises(ValueError):
            validate_feature_columns(["adx",name])
    validate_feature_columns(["adx","funding_rate","open_interest"])
    rows=bars(3)
    rows[1]["meta_json"]={"candle_confirmed":True}
    rows[2]["meta_json"]={"candle_confirmed":False}
    cutoff=T+timedelta(hours=3)
    assert len(closed_context(rows,"H1",cutoff))==2
    assert research_quality(rows,cutoff)["legacy_confirmation_unknown"]==1

def test_causal_oi_change():
    from services.mm.ml_data_contract import causal_derivative_features
    rows=bars(30)
    cutoff=T+timedelta(hours=30)
    for i,oi in [(27,100),(28,110),(29,999)]:
        stamp=(rows[i]["ts"]+timedelta(hours=2)-timedelta(seconds=1)).timestamp()*1000
        rows[i]["meta_json"]={"metrics_fetched_at_ms":stamp,"open_interest":{"oi_ts_ms":stamp,"open_interest":oi}}
    result=causal_derivative_features(rows,cutoff)
    assert result["oi_delta"]==10
    assert abs(result["oi_change_pct"]-10)<1e-9

def test_reconstructed_scores_prefix():
    import json
    from pathlib import Path
    from services.mm.ml_score_replay import reconstruct_scores
    rows=json.loads((Path(__file__).parent/"fixtures/ml01_neon_history.json").read_text())
    for row in rows:
        row["ts"]=datetime.fromisoformat(row["ts"].replace("Z","+00:00"))
        row["open"]=row["close"]
    cutoff=rows[30]["ts"]+timedelta(hours=1)
    result=reconstruct_scores(rows,cutoff)
    assert len(result)==31
    assert result==reconstruct_scores(rows[:31],cutoff)
    assert all(r["ml_action_long_score"] is None for r in result)
    assert all(r["ml_action_short_score"] is None for r in result)

def test_extended_neon_scores():
    import json
    from pathlib import Path
    from services.mm.ml_score_replay import reconstruct_scores
    from services.mm.validation_replay import replay_range_states
    rows=json.loads((Path(__file__).parent/"fixtures/ml01_extended_history.json").read_text())
    for row in rows:
        row["ts"]=datetime.fromisoformat(row["ts"].replace("Z","+00:00"))
        for k in ("open","high","low","close"):
            row[k]=float(row[k])
    rows.sort(key=lambda r:r["ts"])
    context={"events":{"H1":[],"H4":[],"D1":[]},"timestamps":{"H4":[],"D1":[]},
             "snapshots":{"H4":[],"D1":[]},"zones":{"H4":{},"D1":{}},
             "ranges":{"H1":replay_range_states(rows,tf="H1")}}
    cutoff=rows[-1]["ts"]+timedelta(hours=1)
    result=reconstruct_scores(rows,cutoff,context)
    assert len(result)==400
    assert sum(r["ml_deriv_score"] is not None for r in result)>0
    assert any(r["ml_action_long_score"]>0 or r["ml_action_short_score"]>0 for r in result)
    assert result[:350]==reconstruct_scores(rows[:350],rows[349]["ts"]+timedelta(hours=1),context)
