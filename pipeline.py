"""End-to-end run: data -> ABC/VED -> forecast -> replenishment -> expiry risk -> before/after.
Usage:  python pipeline.py        (writes CSVs to outputs/)"""
from pathlib import Path

import numpy as np
import pandas as pd

import data_generator as dg
from classify import abc_ved
from expiry import expiry_risk
from forecasting import evaluate, final_forecast, to_matrix
from replenishment import plan_today
from simulate import run as simulate

OUT = Path("outputs")


def main():
    OUT.mkdir(exist_ok=True)
    if not (dg.OUT / "pharmacy.db").exists():
        dg.save(*dg.generate())
    items, cons, batches = dg.load()

    cls = abc_ved(items, cons)
    cls.to_csv(OUT / "classification.csv", index=False)
    arr, dates = to_matrix(cons, cls["item_id"])
    today = dates[-1] + pd.Timedelta(days=1)

    # 1) forecasting comparison on a 28-day holdout
    metrics, preds, actual = evaluate(arr, dates, cls)
    metrics.to_csv(OUT / "forecast_metrics.csv", index=False)
    print("\nForecast accuracy (28-day holdout):\n", metrics.round(2).to_string(index=False))
    best = metrics.loc[0, "model"]
    hold = []
    for k, name in enumerate(cls["item_id"]):
        for m, p in preds.items():
            hold.append(pd.DataFrame({"date": dates[-28:], "item_id": name, "model": m, "forecast": p[k], "actual": actual[k]}))
    pd.concat(hold).to_csv(OUT / "holdout_predictions.csv", index=False)

    # 2) final forecast with best model; sigma_d from holdout residuals
    fc = final_forecast(best, arr, dates, cls, H=90)
    sigma_d = np.maximum((actual - preds[best]).std(axis=1), 1e-3)
    fdates = pd.date_range(today, periods=90)
    rows = []
    for k, iid in enumerate(cls["item_id"]):
        rows.append(pd.DataFrame({"date": dates[-120:], "item_id": iid, "qty": arr[k, -120:], "type": "actual"}))
        rows.append(pd.DataFrame({"date": fdates, "item_id": iid, "qty": fc[k], "type": "forecast"}))
    pd.concat(rows).to_csv(OUT / "forecast.csv", index=False)

    # 3) replenishment ("what to order today")
    stock = batches.groupby("item_id")["qty"].sum()
    plan = plan_today(cls, stock, fc, sigma_d)
    plan.to_csv(OUT / "order_today.csv", index=False)

    # 4) expiry risk
    risk = expiry_risk(batches, cls, cls["item_id"].tolist(), fc, sigma_d, today)
    risk.to_csv(OUT / "expiry_risk.csv", index=False)

    # 5) before vs after
    summary, detail = simulate(arr, dates, cls, cls)
    summary.to_csv(OUT / "before_after.csv")
    detail.to_csv(OUT / "before_after_items.csv", index=False)
    print("\nBefore vs After (180-day backtest):\n", summary.round(2).to_string())
    print(f"\nBest model: {best} | Items to reorder today: {int(plan.reorder_now.sum())} "
          f"| Expiry value at risk: INR {risk.value_at_risk.sum():,.0f}")


if __name__ == "__main__":
    main()
