"""Before-vs-after backtest over the last `sim_days` days (same demand, same lead-time draws).

Baseline : flat rule of thumb - reorder at 10 days of trailing demand, order up to 30 days.
Optimized: weekly re-plan with LightGBM forecast, VED-based service level, safety stock, ROP,
           EOQ with an expiry cap. Both policies issue stock FEFO.
"""
import numpy as np
import pandas as pd

from forecasting import LGBMForecaster
from replenishment import lead_window_mean, policy_params

BASE, OPT = "Baseline (fixed min-max)", "Optimized (forecast + SS/EOQ)"


def run(arr, dates, items, cls, sim_days=180, seed=7):
    n, T = arr.shape
    T0 = T - sim_days
    # Honest sigma_d: fit before T0-56, measure multi-step error on the 56 days before T0.
    fa = LGBMForecaster(items).fit(arr[:, :T0 - 56], dates[:T0 - 56])
    pa = fa.predict(arr[:, :T0 - 56], dates[:T0 - 56], 56)
    sigma = np.maximum((arr[:, T0 - 56:T0] - pa).std(axis=1), 1e-3)
    fb = LGBMForecaster(items).fit(arr[:, :T0], dates[:T0])

    rng = np.random.default_rng(seed)
    L, Lsd = cls["lead_mean"].values, cls["lead_sd"].values
    lead = np.maximum(1, np.round(rng.normal(L[:, None], Lsd[:, None], (n, sim_days)))).astype(int)
    life_frac = rng.uniform(0.6, 0.9, (n, sim_days))
    res, det = {}, []
    for name in (BASE, OPT):
        m, d = _policy(name, arr, dates, items, cls, fb, sigma, lead, life_frac, T0, sim_days)
        res[name] = m
        det.append(d.assign(policy=name))
    return pd.DataFrame(res).T, pd.concat(det)


def _policy(name, arr, dates, items, cls, fb, sigma, lead, life_frac, T0, S):
    n = arr.shape[0]
    cost, shelf, z = cls["unit_cost"].values, cls["shelf_life"].values, cls["z"].values
    Lm, Lsd = cls["lead_mean"].values, cls["lead_sd"].values
    ann = arr[:, T0 - 365:T0].sum(axis=1)
    batches = [[[int(shelf[i] * 0.5), arr[i, T0 - 28:T0].mean() * 20]] for i in range(n)]   # [expiry_day, qty]
    pipe = [[] for _ in range(n)]                                                        # [arrive, qty, expiry]
    unmet = np.zeros(n); demand_tot = np.zeros(n); stockout_days = np.zeros(n)
    writeoff = np.zeros(n); inv_value = np.zeros(S); sold_value = 0.0
    rop = q = None
    for s in range(S):
        if name == OPT and s % 7 == 0:                      # weekly re-plan from fresh forecast
            fc = fb.predict(arr[:, :T0 + s], dates[:T0 + s], 30)
            d = lead_window_mean(fc, Lm)
            p = policy_params(d, sigma, Lm, Lsd, z, ann, cost, shelf)
            rop, q = p["rop"], p["q"]
        for i in range(n):
            # 1) receive
            for o in [o for o in pipe[i] if o[0] == s]:
                batches[i].append([o[2], o[1]]); pipe[i].remove(o)
            batches[i].sort()                                                              # FEFO
            # 2) expire
            keep = []
            for b in batches[i]:
                if b[0] <= s: writeoff[i] += b[1] * cost[i]
                else: keep.append(b)
            batches[i] = keep
            # 3) dispense FEFO
            need = arr[i, T0 + s]; demand_tot[i] += need; left = need
            for b in batches[i]:
                take = min(b[1], left); b[1] -= take; left -= take
                if left <= 1e-9: break
            batches[i] = [b for b in batches[i] if b[1] > 1e-9]
            unmet[i] += left; stockout_days[i] += left > 1e-6; sold_value += (need - left) * cost[i]
            # 4) order decision
            on_hand = sum(b[1] for b in batches[i]); pos = on_hand + sum(o[1] for o in pipe[i])
            if name == BASE:
                dm = arr[i, T0 + s - 28:T0 + s].mean()
                trigger, order = pos <= 10 * dm, 30 * dm - pos
            else:
                trigger, order = pos <= rop[i], rop[i] + q[i] - pos
            if trigger and order >= 1:
                lt = int(lead[i, s])
                pipe[i].append([s + lt, float(np.ceil(order)), s + lt + int(shelf[i] * life_frac[i, s])])
            inv_value[s] += on_hand * cost[i]
    avg_inv = inv_value.mean()
    V = (cls["ved"] == "V").values
    metrics = {
        "service_level_%": 100 * (1 - unmet.sum() / demand_tot.sum()),
        "service_level_Vital_%": 100 * (1 - unmet[V].sum() / demand_tot[V].sum()),
        "stockout_item_days": int(stockout_days.sum()),
        "expiry_writeoff_INR": writeoff.sum(),
        "avg_inventory_INR": avg_inv,
        "turnover_x_annualised": (sold_value / avg_inv) * (365 / S),
    }
    detail = pd.DataFrame({"item_id": cls["item_id"].values, "name": cls["name"].values, "ved": cls["ved"].values,
                           "fill_rate_%": 100 * (1 - unmet / np.maximum(demand_tot, 1)),
                           "stockout_days": stockout_days, "writeoff_INR": writeoff})
    return metrics, detail
