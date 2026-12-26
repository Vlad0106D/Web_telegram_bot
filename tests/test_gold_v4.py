from datetime import datetime, timedelta, timezone
import pytest
from services.tradfi.gold_v4 import evaluate, pattern

@pytest.mark.parametrize("direction,context,event", [
    ("LONG","рост / HH-HL","bullish rejection"),
    ("SHORT","снижение / LH-LL","bearish rejection"),
])
def test_mirror(direction, context, event):
    p={"setup_type":"TREND","contexts":{"H1":context},"event_chain":[event]}
    assert pattern(direction,75,p)
    assert not pattern(direction,74,p)
    t=datetime(2026,1,1,tzinfo=timezone.utc)
    m=timedelta(minutes=1)
    bars=[dict(bar_ts=t,bar_closed_at=t+m,open=100,low=99,high=101,close=100),
          dict(bar_ts=t+m,bar_closed_at=t+2*m,open=100,low=90,high=110,close=100)]
    r=evaluate(direction,100,1,t,t+timedelta(hours=12),bars,t+2*m)
    assert r["status"]=="ambiguous"
    assert r["net_r"]==pytest.approx(-1)
    assert r["entry_ts"]==t+m

def test_missing_history():
    t=datetime(2026,1,1,tzinfo=timezone.utc)
    h=t+timedelta(hours=12)
    assert evaluate("SHORT",100,1,t,h,[],h)["status"]=="unscorable"


def test_account_overlap():
    from services.tradfi.gold_v4_account import simulate
    rows=[dict(alert_id=1,entry_ts=1,exit_ts=3,net_r=2),
          dict(alert_id=2,entry_ts=3,exit_ts=4,net_r=3),
          dict(alert_id=3,entry_ts=4,exit_ts=5,net_r=-1)]
    r=simulate(rows)
    assert r["trades"]==[1,3]
    assert r["skipped"]==[2]
    assert r["equity"]==pytest.approx(100.98)
    assert r["drawdown"]==pytest.approx(.01)
