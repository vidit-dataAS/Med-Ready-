"""Demand forecasting: Moving Average (baseline) vs Holt-Winters vs LightGBM (global model).

All forecasters take arr: (n_items, T) daily demand and return (n_items, H) forecasts.
"""
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

LAGS = [1, 2, 7, 14, 28]


def to_matrix(cons: pd.DataFrame, item_ids):
    p = cons.pivot(index="date", columns="item_id", values="qty").fillna(0)[list(item_ids)]
    return p.values.T.astype(float), p.index


def ma_forecast(arr, H, window=7):
    return np.repeat(arr[:, -window:].mean(axis=1, keepdims=True), H, axis=1)


def hw_forecast(arr, H, history=140):
    out = np.zeros((arr.shape[0], H))
    for i, y in enumerate(arr[:, -history:]):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = ExponentialSmoothing(y, trend=None, seasonal="add", seasonal_periods=7,
                                         initialization_method="estimated").fit()
                out[i] = np.clip(m.forecast(H), 0, None)
        except Exception:
            out[i] = y[-7:].mean()
    return out


class LGBMForecaster:
    """One global model for all items. Scale-free: target and features are divided by each
    item's trailing 28-day mean, so a 900/day tablet and a 6/day albumin share one model."""

    def __init__(self, items: pd.DataFrame):
        self.cat = items["category"].astype("category").cat.codes.values
        self.idx = np.arange(len(items))
        self.model = None

    def _feat(self, arr, t, date):
        n = arr.shape[0]
        w7, w28 = arr[:, t - 7:t], arr[:, t - 28:t]
        scale = w28.mean(axis=1) + 1e-3
        cols = {f"lag{l}": arr[:, t - l] / scale for l in LAGS}
        cols.update(rm7=w7.mean(1) / scale, rs7=w7.std(1) / scale, log_scale=np.log(scale),
                    dow=np.full(n, date.dayofweek), doy_sin=np.full(n, np.sin(2 * np.pi * date.dayofyear / 365)),
                    doy_cos=np.full(n, np.cos(2 * np.pi * date.dayofyear / 365)),
                    cat=self.cat, item=self.idx)
        return pd.DataFrame(cols), scale

    def fit(self, arr, dates):
        X, y = [], []
        for t in range(28, arr.shape[1]):
            f, scale = self._feat(arr, t, dates[0] + pd.Timedelta(days=t))
            X.append(f)
            y.append(arr[:, t] / scale)
        self.model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                                       min_child_samples=20, subsample=0.8, subsample_freq=1,
                                       colsample_bytree=0.8, random_state=42, verbose=-1)
        self.model.fit(pd.concat(X), np.concatenate(y))
        return self

    def predict(self, arr, dates, H):
        T = arr.shape[1]
        ext = np.hstack([arr, np.zeros((arr.shape[0], H))])
        for h in range(H):
            t = T + h
            f, scale = self._feat(ext, t, dates[0] + pd.Timedelta(days=t))
            ext[:, t] = np.clip(self.model.predict(f), 0, None) * scale
        return ext[:, T:]


def _weekly(a):
    return a.reshape(a.shape[0], -1, 7).sum(axis=2)


def evaluate(arr, dates, items, holdout=28):
    """Hold out the last `holdout` days; compare all models. Returns (metrics, preds, actual)."""
    train, test, d_tr = arr[:, :-holdout], arr[:, -holdout:], dates[:-holdout]
    lg = LGBMForecaster(items).fit(train, d_tr)
    preds = {"Moving Avg (7d)": ma_forecast(train, holdout),
             "Holt-Winters": hw_forecast(train, holdout),
             "LightGBM": lg.predict(train, d_tr, holdout)}
    rows = []
    for name, p in preds.items():
        rows.append({"model": name,
                     "WAPE_%": 100 * np.abs(test - p).sum() / test.sum(),
                     "MAPE_weekly_%": 100 * np.mean(np.abs(_weekly(test) - _weekly(p)) / np.maximum(_weekly(test), 1)),
                     "bias_%": 100 * (p.sum() - test.sum()) / test.sum()})
    return pd.DataFrame(rows).sort_values("WAPE_%").reset_index(drop=True), preds, test


def final_forecast(model_name, arr, dates, items, H=90):
    if model_name == "LightGBM":
        return LGBMForecaster(items).fit(arr, dates).predict(arr, dates, H)
    if model_name == "Holt-Winters":
        return hw_forecast(arr, H)
    return ma_forecast(arr, H)
