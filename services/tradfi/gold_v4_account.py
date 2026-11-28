"""Independent closed-trade account report, not execution."""
def simulate(rows, initial=100.0):
    equity=peak=initial
    busy=None
    trades=[]
    skipped=[]
    drawdown=0.0
    for row in sorted(rows,key=lambda r:(r["entry_ts"],r["alert_id"])):
        if busy is not None and row["entry_ts"] <= busy:
            skipped.append(row["alert_id"])
            continue
        if equity <= 0:
            break
        if row.get("exit_ts") is None or row.get("net_r") is None:
            break  # unresolved position prevents later account attribution
        equity=max(0,equity*(1+.01*row["net_r"]))
        busy=row["exit_ts"]
        peak=max(peak,equity)
        drawdown=max(drawdown,1-equity/peak)
        trades.append(row["alert_id"])
    return dict(equity=equity,drawdown=drawdown,trades=trades,skipped=skipped)
