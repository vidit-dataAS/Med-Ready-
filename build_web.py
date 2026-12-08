"""Export outputs/*.csv to public/data.json for the static (Vercel) dashboard.

Run after pipeline.py:  python build_web.py
"""
import json
from pathlib import Path

import pandas as pd

OUT, WEB = Path("outputs"), Path("public")


def records(df, cols=None, nd=2):
    df = df[cols] if cols else df
    return json.loads(df.round(nd).to_json(orient="records"))


def main():
    r = lambda f, **k: pd.read_csv(OUT / f, **k)
    cls, order, risk = r("classification.csv"), r("order_today.csv"), r("expiry_risk.csv")
    fc, met, hold = r("forecast.csv"), r("forecast_metrics.csv"), r("holdout_predictions.csv")
    ba, ba_items = r("before_after.csv", index_col=0), r("before_after_items.csv")

    # Per-item series, kept compact: {item_id: {actual: [[date, qty]...], forecast: [...]}}
    series = {}
    for (iid, typ), g in fc.groupby(["item_id", "type"]):
        series.setdefault(iid, {})[typ] = g[["date", "qty"]].round(1).values.tolist()
    holdout = {}
    for iid, g in hold.groupby("item_id"):
        p = g.pivot_table(index="date", columns="model", values="forecast").round(2)
        p["Actual"] = g.groupby("date").actual.first()
        holdout[iid] = {"dates": p.index.tolist(), **{c: p[c].tolist() for c in p.columns}}

    data = {
        "kpi": {
            "reorder": int(order.reorder_now.sum()),
            "vital_risk": int(((order.ved == "V") & (order["stockout_prob_%"] > 25)).sum()),
            "expiry_value": float(risk.value_at_risk.sum()),
            "best_model": met.loc[0, "model"],
            "best_wape": float(met.loc[0, "WAPE_%"]),
        },
        "order": records(order, ["item_id", "name", "abc", "ved", "on_hand", "days_cover", "reorder_point",
                                 "safety_stock", "eoq", "order_qty", "order_value", "stockout_prob_%", "reorder_now"], 1),
        "risk": records(risk, nd=1),
        "classification": records(cls, ["item_id", "name", "category", "abc", "ved", "control",
                                        "annual_value", "service_level"]),
        "metrics": records(met),
        "before_after": {"metrics": list(ba.columns), "policies": list(ba.index),
                         "values": ba.round(2).values.tolist()},
        "before_after_items": records(ba_items),
        "series": series,
        "holdout": holdout,
    }
    WEB.mkdir(exist_ok=True)
    (WEB / "data.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {WEB / 'data.json'} ({(WEB / 'data.json').stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
