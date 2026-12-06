"""Expiry-risk model (FEFO): probability a batch expires before it is consumed."""
import numpy as np
import pandas as pd


def expiry_risk(batches, items, item_ids, fc, sigma_d, today, n_sims=2000, seed=0):
    """FEFO: a batch only starts being consumed after all earlier-expiring batches of the same
    item are used up. Demand until expiry D ~ Normal(sum of forecast, sigma_d*sqrt(days)).
    unused = clip(batch_qty - max(D - units_ahead, 0), 0, batch_qty)."""
    rng = np.random.default_rng(seed)
    idx = {iid: i for i, iid in enumerate(item_ids)}
    meta = items.set_index("item_id")
    rows = []
    for iid, g in batches.sort_values("expiry_date").groupby("item_id"):
        i, ahead = idx[iid], 0
        cum = np.cumsum(fc[i])
        tail = fc[i, -28:].mean()
        for b in g.itertuples():
            days = max((b.expiry_date - today).days, 0)
            mu = 0.0 if days == 0 else (cum[days - 1] if days <= len(cum) else cum[-1] + (days - len(cum)) * tail)
            sd = sigma_d[i] * np.sqrt(max(days, 1))
            D = np.clip(rng.normal(mu, sd, n_sims), 0, None)
            unused = np.clip(b.qty - np.clip(D - ahead, 0, None), 0, b.qty)
            p = float((unused >= max(1, 0.05 * b.qty)).mean())
            exp_unused = float(unused.mean())
            cost = float(meta.loc[iid, "unit_cost"])
            rows.append({"batch_id": b.batch_id, "item_id": iid, "name": meta.loc[iid, "name"],
                         "qty": b.qty, "units_ahead_FEFO": int(ahead), "days_to_expiry": days,
                         "expiry_prob_%": 100 * p, "expected_unused": exp_unused,
                         "value_at_risk": exp_unused * cost, "action": _action(p, days)})
            ahead += b.qty
    return pd.DataFrame(rows).sort_values("value_at_risk", ascending=False).reset_index(drop=True)


def _action(p, days):
    if p < 0.20:
        return "OK - monitor"
    if p < 0.50:
        return "Issue first (FEFO) and hold reorders"
    if days > 30:
        return "Transfer to high-demand ward/hospital or return to supplier"
    if days > 14:
        return "Discount / transfer now"
    return "Immediate transfer; prepare write-off"
