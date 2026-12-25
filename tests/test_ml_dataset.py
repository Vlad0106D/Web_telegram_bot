from datetime import datetime,timedelta,timezone
import pytest
from services.mm.ml_dataset import build_dataset,supervised_matrix,COLUMNS,HORIZONS

def history(n=100):
    t=datetime(2026,1,1,tzinfo=timezone.utc)
    return [dict(ts=t+timedelta(hours=i),open=100+i,high=102+i,low=99+i,close=101+i,volume=1000+i) for i in range(n)]

def test_dataset_contract():
    rows=history()
    cutoff=rows[-1]["ts"]+timedelta(hours=1)
    result=build_dataset(rows,[],cutoff)
    assert len(result)==100
    assert tuple(result[0]["features"])==COLUMNS
    for h in HORIZONS:
        matrix=supervised_matrix(result,h,cutoff)
        assert len(matrix["X"])==100-h
        assert matrix["y"]==[1]*(100-h)
    early=rows[59]["ts"]+timedelta(hours=1)
    prefix=build_dataset(rows,[],early)
    assert [r["features"] for r in prefix]==[r["features"] for r in result[:60]]
    assert supervised_matrix(prefix,24,early)==supervised_matrix(result,24,early)

def test_future_score_rejected():
    rows=history()
    with pytest.raises(ValueError,match="Future score"):
        build_dataset(rows,[dict(event_ts=rows[0]["ts"],available_ts=rows[1]["ts"]+timedelta(hours=1))],rows[-1]["ts"]+timedelta(hours=1))

def test_closed_mtf_and_ambiguous_execution():
    from services.mm.ml_dataset import execution_label
    rows=history()
    cutoff=rows[0]["ts"]+timedelta(hours=1)
    assert build_dataset(rows,[],cutoff,{"H4":rows})[0]["features"]["h4_range_pct"] is None
    assert execution_label([dict(open=100,high=103,low=98,close=101)],1,1)=={"status":"ambiguous_sl","r":-1.0}
