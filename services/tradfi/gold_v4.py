"""Frozen P4-C research rules; no exchange execution."""
from datetime import timedelta

ENGINE_VERSION = "gold_engine_v4"
COST_RATE = 0.0005
MINUTE = timedelta(minutes=1)


def pattern(direction, score, payload):
    if score < 75 or payload.get("setup_type") != "TREND":
        return None
    context = (payload.get("contexts") or {}).get("H1")
    events = payload.get("event_chain") or []
    if direction == "SHORT" and context == "снижение / LH-LL" and "bearish rejection" in events:
        return "p4c_short_v1"
    if direction == "LONG" and context == "рост / HH-HL" and "bullish rejection" in events:
        return "p4c_long_beta_v1"
    return None


def evaluate(direction, entry, risk, first, horizon, bars, now):
    """Evaluate contiguous closed M1 history; never infer missing candles."""
    side = 1 if direction == "LONG" else -1
    if direction not in ("LONG", "SHORT") or entry <= 0 or risk <= 0:
        raise ValueError("Invalid setup")
    by_ts = {b["bar_ts"]: b for b in bars if b["bar_closed_at"] <= min(now, horizon)}
    end = first + 60 * MINUTE
    ts = first
    extreme = entry
    confirmation = None
    while ts < end:
        b = by_ts.get(ts)
        if b is None:
            return {"status": "unscorable" if now >= horizon else "waiting"}
        extreme = min(extreme, b["low"]) if side == 1 else max(extreme, b["high"])
        if side * (entry - extreme) >= .5 * risk and side * (b["close"] - extreme) >= .75 * risk:
            confirmation = b["bar_closed_at"]
            break
        ts += MINUTE
    if confirmation is None:
        return {"status": "no_fill"}
    b = by_ts.get(confirmation)
    if b is None:
        return {"status": "unscorable" if now >= horizon else "confirmed", "confirmation_ts": confirmation}
    price = b["open"]
    stop, target = price - side * 3 * risk, price + side * 9 * risk
    result = dict(status="open", confirmation_ts=confirmation, entry_ts=confirmation,
                  entry_price=price, stop=stop, target=target)
    ts = confirmation
    favorable = adverse = 0.0
    while ts + MINUTE <= min(now, horizon):
        b = by_ts.get(ts)
        if b is None:
            result["status"] = "unscorable" if now >= horizon else "open"
            return result
        best = b["high"] if side == 1 else b["low"]
        worst = b["low"] if side == 1 else b["high"]
        favorable = max(favorable, side * (best-price))
        adverse = min(adverse, side * (worst-price))
        result.update(mfe_pct=100*favorable/price, mae_pct=100*adverse/price)
        sl = side * (worst-stop) <= 0
        tp = side * (best-target) >= 0
        if sl or tp or ts + 2 * MINUTE > horizon:
            exit_price = (min(stop,b["open"]) if side == 1 else max(stop,b["open"])) if sl else target if tp else b["close"]
            cost = price * COST_RATE
            result.update(status="ambiguous" if sl and tp else "sl" if sl else "tp" if tp else "timeout",
                          exit_ts=b["bar_closed_at"], exit_price=exit_price,
                          net_r=(side*(exit_price-price)-cost)/(3*risk+cost))
            return result
        ts += MINUTE
    return result
