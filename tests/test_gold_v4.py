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
