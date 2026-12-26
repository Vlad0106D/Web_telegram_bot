import json
from pathlib import Path
from datetime import datetime,timedelta
import pytest
from services.tradfi.gold_v4 import evaluate
from services.tradfi.gold_v4_account import simulate

def dt(s):
    return datetime.fromisoformat(s.replace("Z","+00:00"))

def test_historical_parity():
    rows=json.loads((Path(__file__).parent/"fixtures/gold_v4_replay.json").read_text())
    assert len(rows)==32
    results={"SHORT":[],"LONG":[]}
    for a in rows:
        first=dt(a["first_eligible_bar_ts"])
        horizon=dt(a["horizon_end_ts"])
        bars=[dict(bar_ts=dt(t),bar_closed_at=dt(t)+timedelta(minutes=1),open=float(o),high=float(h),low=float(l),close=float(c)) for t,o,h,l,c in a["bars"]]
        assert len(bars)==719
        r=evaluate(a["direction"],float(a["entry_price"]),abs(float(a["entry_price"])-float(a["stop_price"])),first,horizon,bars,horizon)
        if "net_r" in r:
            results[a["direction"]].append(dict(r,alert_id=a["id"]))
        else:
            assert r["status"]=="no_fill"
    assert len(results["SHORT"])==20
    assert len(results["LONG"])==4
    assert sum(r["net_r"] for r in results["SHORT"])==pytest.approx(22.9816113834)
    assert sum(r["net_r"] for r in results["LONG"])==pytest.approx(-.7435258118)
    account=simulate(results["SHORT"])
    assert len(account["trades"])==17
    assert len(account["skipped"])==3
    assert account["equity"]==pytest.approx(119.56,abs=.01)
