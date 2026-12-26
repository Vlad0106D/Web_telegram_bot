import os
import math
from datetime import timedelta
import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from services.tradfi.gold_v4 import pattern, evaluate

def regime(conn, ts):
    values=[]
    for hours,n,threshold in [(24,5,.01),(4,6,.005)]:
        boundary=ts.replace(hour=(ts.hour//hours)*hours,minute=0,second=0,microsecond=0)
        start=boundary-timedelta(hours=hours*n)
        rows=conn.execute("""SELECT bar_ts,open,close FROM tradfi_gold_m1_bars
            WHERE source_symbol='XAU-USDT-SWAP' AND bar_ts >= %s AND bar_ts < %s
            ORDER BY bar_ts""",(start,boundary)).fetchall()
        if len(rows)!=hours*n*60 or any(r["bar_ts"]!=start+timedelta(minutes=i) for i,r in enumerate(rows)):
            return "UNKNOWN"
        change=rows[-1]["close"]/rows[0]["open"]-1
        values.append(1 if change>=threshold else -1 if change<=-threshold else 0)
    return {(1,1):"BULLISH_ALIGNED",(-1,-1):"BEARISH_ALIGNED",(1,-1):"BULLISH_PULLBACK",(-1,1):"BEARISH_PULLBACK"}.get(tuple(values),"MIXED_NEUTRAL")

def _initialize(conn, now):
    conn.execute("SET TIME ZONE 'UTC'")
    conn.execute("SELECT pg_advisory_xact_lock(hashtext('gold-v4'))")
    conn.execute("""CREATE TABLE IF NOT EXISTS tradfi_gold_v4_state (
        alert_id bigint PRIMARY KEY REFERENCES tradfi_gold_alerts(id),
        pattern text NOT NULL, status text NOT NULL DEFAULT 'waiting',
        result jsonb NOT NULL DEFAULT '{}'::jsonb,
        notified_at timestamptz, created_at timestamptz DEFAULT now()
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS tradfi_gold_v4_config (
        id integer PRIMARY KEY, started_at timestamptz NOT NULL
    )""")
    conn.execute("INSERT INTO tradfi_gold_v4_config VALUES (1,%s) ON CONFLICT DO NOTHING", (now,))

def initialize(now):
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        _initialize(conn, now)

def advance(now, reference_price, notify=True):
    with psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row) as conn:
        _initialize(conn, now)
        for a in conn.execute("""SELECT a.* FROM tradfi_gold_alerts a
            WHERE a.alert_type='ENTRY_CONFIRMED'
            AND a.ts >= (SELECT started_at FROM tradfi_gold_v4_config WHERE id=1)
            AND a.payload_json->>'engine_version'='gold_engine_v3'
            AND NOT EXISTS (SELECT 1 FROM tradfi_gold_v4_state s WHERE s.alert_id=a.id)
            ORDER BY a.id""").fetchall():
            p = pattern(a["direction"], a["entry_score"], a["payload_json"])
            conn.execute("INSERT INTO tradfi_gold_v4_state(alert_id,pattern,status) VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",(a["id"],p or "rejected","waiting" if p else "filtered"))
        messages=[]
        candidates=[]
        for a in conn.execute("""SELECT s.*,a.ts,a.price,a.direction,a.entry_score,a.payload_json
            FROM tradfi_gold_v4_state s JOIN tradfi_gold_alerts a ON a.id=s.alert_id
            WHERE s.status IN ('waiting','confirmed','open') ORDER BY a.ts,a.id""").fetchall():
            first=a["ts"].replace(second=0,microsecond=0)+timedelta(minutes=1)
            horizon=a["ts"]+timedelta(hours=12)
            try:
                entry=float(a["price"])
                stop=float(a["payload_json"]["stop"])
                target=float(a["payload_json"]["target"])
                side=1 if a["direction"]=="LONG" else -1
                if not all(math.isfinite(x) and x>0 for x in (entry,stop,target)) or side*(entry-stop)<=0 or side*(target-entry)<=0:
                    raise ValueError("invalid levels")
                risk=abs(entry-stop)
            except (ValueError,TypeError,KeyError):
                conn.execute("UPDATE tradfi_gold_v4_state SET status='unscorable',result=%s WHERE alert_id=%s",(Jsonb({"reason":"invalid_levels"}),a["alert_id"]))
                continue
            bars=conn.execute("""SELECT * FROM tradfi_gold_m1_bars
                WHERE source_symbol='XAU-USDT-SWAP' AND bar_ts >= %s AND bar_closed_at <= %s ORDER BY bar_ts""",(first,min(now,horizon))).fetchall()
            r=evaluate(a["direction"],entry,risk,first,horizon,bars,now)
            serial={k:v.isoformat() if hasattr(v,"isoformat") else v for k,v in r.items()}
            serial["market_regime"]=a["result"].get("market_regime") or regime(conn,a["ts"])
            serial["engine_version"]="gold_engine_v4"
            serial["outcome_version"]="gold_outcome_v2"
            conn.execute("UPDATE tradfi_gold_v4_state SET status=%s,result=%s WHERE alert_id=%s",(r["status"],Jsonb(serial),a["alert_id"]))
            candidates.append((a,r))
        for a,r in sorted(candidates, key=lambda pair: (pair[1].get('entry_ts', now),pair[0]['alert_id'])):
            if notify and r["status"]=="open" and not a["notified_at"] and now-r["entry_ts"] <= timedelta(minutes=3):
                if a["direction"] == "SHORT":
                    busy = conn.execute("""SELECT 1 FROM tradfi_gold_v4_state
                        WHERE pattern='p4c_short_v1' AND notified_at IS NOT NULL
                        AND alert_id<>%s AND (status IN ('open','confirmed','waiting')
                        OR (result->>'exit_ts')::timestamptz >= %s)
                        LIMIT 1""",(a["alert_id"],r["entry_ts"])).fetchone()
                    if busy:
                        continue
                # Claim before delivery: at-most-once, possible loss on send failure.
                mode="BETA — экспериментальный сигнал" if a["direction"]=="LONG" else "STANDARD — исследовательский кандидат"
                conn.execute("UPDATE tradfi_gold_v4_state SET notified_at=%s WHERE alert_id=%s", (now,a["alert_id"]))
                messages.append((a["alert_id"], f"🥇 GOLD V4 | {a['direction']} | {mode}\nScore: {a['entry_score']}/100\nРасчётный вход OKX: {r['entry_price']:.2f}\nТекущая цена OKX: {reference_price:.2f}\nSL: {r['stop']:.2f} | TP: {r['target']:.2f}\nRR 1:3 до расходов. Сверить Bybit. Не автоматическая сделка."))
        return messages

def mark_notified(alert_id, now):
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        conn.execute("UPDATE tradfi_gold_v4_state SET notified_at=%s WHERE alert_id=%s",(now,alert_id))


def account_report():
    from services.tradfi.gold_v4_account import simulate
    with psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row) as conn:
        rows=conn.execute("""SELECT alert_id,result FROM tradfi_gold_v4_state
            WHERE pattern='p4c_short_v1' AND result ? 'entry_ts'""").fetchall()
    return simulate([dict(row["result"],alert_id=row["alert_id"]) for row in rows])
