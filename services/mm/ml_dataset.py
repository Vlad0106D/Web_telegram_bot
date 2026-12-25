"""ML-02: versioned BTC H1 observation contract, read-only."""
from datetime import timedelta
from math import isfinite, sqrt
from bisect import bisect_right
from services.mm.ml_training_inputs import FEATURE_COLUMNS
from services.mm.ml_data_contract import adx,validate_feature_columns

VERSION="btc_ml_dataset_v1"
HORIZONS=(1,4,12,24,48)
PRICE_COLUMNS=("return_1h","return_4h","return_24h","range_pct","volume","adx")
TECH_COLUMNS=("rsi14","ema12_distance","ema26_distance","atr14_pct","bb_z20")
MTF_COLUMNS=tuple(f"{tf.lower()}_{k}" for tf in ("H4","D1","W1") for k in ("return_1","range_pct","rsi14"))
MM_STATES=('HOLDING','PENDING_ACCEPT_UP','PENDING_ACCEPT_DOWN','ACCEPT_UP','ACCEPT_DOWN')
MM_COLUMNS=tuple('mm_'+s.lower() for s in MM_STATES)+('mm_range_unknown',)
EVENT_COLUMNS=('mm_pressure','mm_sweep','mm_reclaim','mm_accept','mm_event_unknown')
COLUMNS=PRICE_COLUMNS+FEATURE_COLUMNS+TECH_COLUMNS+MTF_COLUMNS+MM_COLUMNS+EVENT_COLUMNS

def technical(rows):
    closes=[float(r["close"]) for r in rows]
    p=closes[-1]
    def ema(n):
        if len(closes)<n: return None
        v=sum(closes[:n])/n
        for x in closes[n:]: v+=(x-v)*2/(n+1)
        return p/v-1
    changes=[b-a for a,b in zip(closes,closes[1:])][-14:]
    gain=sum(max(x,0) for x in changes); loss=sum(max(-x,0) for x in changes)
    rsi=(100*gain/(gain+loss) if gain+loss else 50) if len(changes)==14 else None
    tr=[max(float(b["high"])-float(b["low"]),abs(float(b["high"])-float(a["close"])),abs(float(b["low"])-float(a["close"]))) for a,b in zip(rows,rows[1:])][-14:]
    window=closes[-20:]; mean=sum(window)/len(window); sd=sqrt(sum((x-mean)**2 for x in window)/len(window))
    return dict(rsi14=rsi,ema12_distance=ema(12),ema26_distance=ema(26),atr14_pct=sum(tr)/14/p if len(tr)==14 else None,bb_z20=(p-mean)/sd if len(window)==20 and sd else None)


def execution_label(path,atr,side):
    if not path or atr is None or atr<=0: return None
    entry=float(path[0]["open"]); stop=entry-side*atr; target=entry+side*1.5*atr
    for b in path:
        o,h,l=map(float,(b["open"],b["high"],b["low"]))
        adverse=l<=stop if side==1 else h>=stop
        favorable=h>=target if side==1 else l<=target
        if side*(o-stop)<=0: return {"status":"sl","r":side*(o-entry)/atr}
        if adverse: return {"status":"ambiguous_sl" if favorable else "sl","r":-1.0}
        if favorable: return {"status":"tp","r":1.5}
    return {"status":"timeout","r":side*(float(path[-1]["close"])-entry)/atr}

def build_dataset(bars,scores,as_of,mtf=None):
    validate_feature_columns(COLUMNS)
    rows=sorted((r for r in bars if r["ts"]+timedelta(hours=1)<=as_of
                 and (r.get("meta_json") or {}).get("candle_confirmed") is not False),key=lambda r:r["ts"])
    if any(b["ts"]-a["ts"]!=timedelta(hours=1) for a,b in zip(rows,rows[1:])):
        raise ValueError("Non-contiguous H1 history")
    by_ts={r["event_ts"]:r for r in scores}
    if len(by_ts)!=len(scores): raise ValueError("Duplicate score timestamps")
    higher={}
    for tf,hours in (("H4",4),("D1",24),("W1",168)):
        history=sorted((r for r in (mtf or {}).get(tf,[]) if (r.get("meta_json") or {}).get("candle_confirmed") is not False),key=lambda r:r["ts"])
        higher[tf]=(history,[r["ts"]+timedelta(hours=hours) for r in history])
    observations=[]
    for i,r in enumerate(rows):
        cutoff=r["ts"]+timedelta(hours=1)
        price=float(r["close"])
        if not isfinite(price) or price<=0: raise ValueError("Invalid close")
        features={f"return_{h}h":price/float(rows[i-h]["close"])-1 if i>=h else None for h in (1,4,24)}
        features.update(range_pct=(float(r["high"])-float(r["low"]))/price,
                        volume=float(r["volume"]) if r.get("volume") is not None else None,
                        adx=adx([{k:float(b[k]) for k in ("high","low","close")} for b in rows[max(0,i-119):i+1]]))
        score=by_ts.get(r["ts"],{})
        if score and score["available_ts"]>cutoff: raise ValueError("Future score")
        features.update({k:score.get(k) for k in FEATURE_COLUMNS})
        features.update(technical(rows[max(0,i-119):i+1]))
        for tf,(history,ends) in higher.items():
            j=bisect_right(ends,cutoff)-1
            values=(None,None,None)
            if j>=0:
                bar=history[j]; close=float(bar["close"])
                values=(close/float(history[j-1]["close"])-1 if j>0 else None,(float(bar["high"])-float(bar["low"]))/close,technical(history[max(0,j-119):j+1])["rsi14"])
            features.update({f"{tf.lower()}_{k}":v for k,v in zip(("return_1","range_pct","rsi14"),values)})
        state=score.get("mm_range_state")
        features.update({"mm_"+s.lower():int(state==s) for s in MM_STATES})
        features["mm_range_unknown"]=int(state not in MM_STATES)
        event=str(score.get("mm_action_event") or "").lower()
        features.update({"mm_"+k:int(k in event) for k in ("pressure","sweep","reclaim","accept")})
        features["mm_event_unknown"]=int(not any(features[k] for k in EVENT_COLUMNS[:-1]))
        labels={}
        for h in HORIZONS:
            if i+h>=len(rows): labels[h]=None; continue
            path=rows[i+1:i+h+1]
            ret=float(path[-1]["close"])/price-1
            labels[h]={"return":ret,"direction":int(ret>0)-int(ret<0),
                       "mfe_long":max(float(b["high"]) for b in path)/price-1,
                       "mae_long":min(float(b["low"]) for b in path)/price-1,
                       "available_ts":path[-1]["ts"]+timedelta(hours=1),
                       "long_execution":execution_label(path,features["atr14_pct"]*price if features["atr14_pct"] is not None else None,1),
                       "short_execution":execution_label(path,features["atr14_pct"]*price if features["atr14_pct"] is not None else None,-1)}
        observations.append({"symbol":"BTC-USDT","version":VERSION,"event_ts":r["ts"],
                             "available_ts":cutoff,"features":features,"labels":labels})
    return observations

def supervised_matrix(observations,horizon,as_of):
    if horizon not in HORIZONS: raise ValueError("Unknown horizon")
    selected=[r for r in observations if r["available_ts"]<=as_of and r["labels"][horizon] is not None
              and r["labels"][horizon]["available_ts"]<=as_of]
    return {"columns":COLUMNS,"X":[[r["features"][k] for k in COLUMNS] for r in selected],
            "y":[r["labels"][horizon]["direction"] for r in selected],
            "event_ts":[r["event_ts"] for r in selected]}

def load_dataset(conn,as_of):
    from services.mm.ml_score_replay import load_reconstructed_scores
    snapshots={}
    for tf,hours in (("H1",1),("H4",4),("D1",24),("W1",168)):
        snapshots[tf]=conn.execute("""SELECT ts,open,high,low,close,volume,meta_json
            FROM mm_snapshots WHERE symbol='BTC-USDT' AND tf=%s AND ts<=%s
            ORDER BY ts""",(tf,as_of-timedelta(hours=hours))).fetchall()
    return build_dataset(snapshots["H1"],load_reconstructed_scores(conn,as_of),as_of,snapshots)
