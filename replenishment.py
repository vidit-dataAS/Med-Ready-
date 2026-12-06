"""Replenishment engine: safety stock, reorder point, EOQ, and today's order table."""
import numpy as np
import pandas as pd
from scipy.stats import norm

ORDER_COST = 500       # INR per purchase order
HOLD_RATE = 0.20       # annual holding cost as fraction of unit cost


def policy_params(d_mean, sigma_d, lead_mean, lead_sd, z, annual_qty, unit_cost, shelf_life):
    """All inputs are numpy arrays over items.
    SS  = z * sqrt(L*sigma_d^2 + d^2*sigma_L^2)      (demand AND lead-time variability)
    ROP = d*L + SS
    EOQ = sqrt(2*D*S / (h*c)), clipped to [7 days, min(35% of shelf life, 45 days)] of demand
    """
    mu_L = d_mean * lead_mean
    sig_LT = np.sqrt(lead_mean * sigma_d ** 2 + (d_mean * lead_sd) ** 2)
    ss = z * sig_LT
    rop = mu_L + ss
    eoq = np.sqrt(2 * annual_qty * ORDER_COST / (HOLD_RATE * unit_cost))
    q = np.clip(eoq, d_mean * 7, d_mean * np.minimum(0.35 * shelf_life, 45))
    return {"mu_L": mu_L, "sig_LT": sig_LT, "ss": ss, "rop": rop, "eoq": eoq, "q": q}


def lead_window_mean(fc, lead_mean):
    return np.array([fc[i, :int(np.ceil(l))].mean() for i, l in enumerate(lead_mean)])


def plan_today(cls: pd.DataFrame, stock: pd.Series, fc, sigma_d) -> pd.DataFrame:
    """cls: classification frame (row order = forecast row order)."""
    d = lead_window_mean(fc, cls["lead_mean"].values)
    p = policy_params(d, sigma_d, cls["lead_mean"].values, cls["lead_sd"].values, cls["z"].values,
                      cls["annual_qty"].values, cls["unit_cost"].values, cls["shelf_life"].values)
    on_hand = stock.reindex(cls["item_id"]).fillna(0).values
    out = cls[["item_id", "name", "category", "abc", "ved", "control", "unit_cost", "service_level"]].copy()
    out["on_hand"] = on_hand
    out["fcst_daily"] = d
    out["days_cover"] = on_hand / np.maximum(d, 1e-6)
    out["safety_stock"], out["reorder_point"], out["eoq"] = p["ss"], p["rop"], p["eoq"]
    out["stockout_prob_%"] = 100 * (1 - norm.cdf((on_hand - p["mu_L"]) / np.maximum(p["sig_LT"], 1e-6)))
    out["reorder_now"] = on_hand <= p["rop"]
    out["order_qty"] = np.where(out["reorder_now"], np.ceil(p["rop"] + p["q"] - on_hand), 0).astype(int)
    out["order_value"] = out["order_qty"] * out["unit_cost"]
    out["ved_rank"] = out["ved"].map({"V": 0, "E": 1, "D": 2})
    return out.sort_values(["reorder_now", "ved_rank", "stockout_prob_%"], ascending=[False, True, False]).drop(columns="ved_rank")
