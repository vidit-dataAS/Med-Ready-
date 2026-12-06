"""MediStock dashboard.  Run:  python pipeline.py && streamlit run app.py"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

OUT = Path("outputs")
st.set_page_config(page_title="MediStock", page_icon="💊", layout="wide")

if not (OUT / "order_today.csv").exists():
    st.error("No outputs found. Run `python pipeline.py` first.")
    st.stop()


@st.cache_data
def load():
    r = lambda f, **k: pd.read_csv(OUT / f, **k)
    return dict(cls=r("classification.csv"), order=r("order_today.csv"), risk=r("expiry_risk.csv"),
                fc=r("forecast.csv", parse_dates=["date"]), met=r("forecast_metrics.csv"),
                hold=r("holdout_predictions.csv", parse_dates=["date"]),
                ba=r("before_after.csv", index_col=0), ba_items=r("before_after_items.csv"))


D = load()
order, risk, cls = D["order"], D["risk"], D["cls"]
st.title("💊 MediStock - Hospital Pharmacy Inventory Optimizer")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Items to reorder today", int(order.reorder_now.sum()))
c2.metric("Critical (Vital) items at >25% stock-out risk",
          int(((order.ved == "V") & (order["stockout_prob_%"] > 25)).sum()))
c3.metric("Expiry value at risk (INR)", f"{risk.value_at_risk.sum():,.0f}")
c4.metric("Best forecast WAPE", f"{D['met'].loc[0, 'WAPE_%']:.1f}% ({D['met'].loc[0, 'model']})")

t1, t2, t3, t4, t5, t6 = st.tabs(["Order today", "Stock-out risk", "Expiry risk (FEFO)",
                                  "Forecasts", "ABC x VED", "Before vs After"])

with t1:
    st.subheader("What to order today")
    only = st.checkbox("Show only items to reorder", value=True)
    view = order[order.reorder_now] if only else order
    st.dataframe(view[["name", "abc", "ved", "on_hand", "days_cover", "reorder_point", "safety_stock", "eoq",
                       "order_qty", "order_value", "stockout_prob_%"]].round(1), use_container_width=True, hide_index=True)
    st.metric("Total PO value (INR)", f"{view.order_value.sum():,.0f}")

with t2:
    st.subheader("Probability of stock-out during supplier lead time")
    top = order.sort_values("stockout_prob_%", ascending=False).head(15)
    st.plotly_chart(px.bar(top, x="stockout_prob_%", y="name", color="ved", orientation="h").update_yaxes(autorange="reversed"),
                    use_container_width=True)

with t3:
    st.subheader("Batches likely to expire unused")
    st.metric("Working capital locked in at-risk stock (INR)", f"{risk.value_at_risk.sum():,.0f}")
    st.dataframe(risk[risk["expiry_prob_%"] >= 20].round(1), use_container_width=True, hide_index=True)

with t4:
    name = st.selectbox("Item", cls["name"])
    iid = cls.loc[cls.name == name, "item_id"].iloc[0]
    f = D["fc"][D["fc"].item_id == iid]
    st.plotly_chart(px.line(f, x="date", y="qty", color="type", title=f"{name}: last 120 days + 90-day forecast"),
                    use_container_width=True)
    h = D["hold"][D["hold"].item_id == iid]
    h = h.pivot_table(index="date", columns="model", values="forecast").join(h.groupby("date").actual.first())
    st.plotly_chart(px.line(h, title="28-day holdout: models vs actual"), use_container_width=True)
    st.dataframe(D["met"].round(2), hide_index=True)

with t5:
    mat = cls.groupby(["abc", "ved"]).size().reset_index(name="items")
    st.plotly_chart(px.density_heatmap(mat, x="ved", y="abc", z="items", text_auto=True,
                                       category_orders={"ved": ["V", "E", "D"], "abc": ["A", "B", "C"]}),
                    use_container_width=True)
    st.dataframe(cls[["name", "abc", "ved", "control", "annual_value", "service_level"]].round(2),
                 use_container_width=True, hide_index=True)

with t6:
    st.subheader("180-day backtest, same demand and lead times for both policies")
    st.dataframe(D["ba"].round(2).T, use_container_width=True)
    bi = D["ba_items"]
    st.plotly_chart(px.bar(bi.groupby("policy").stockout_days.sum().reset_index(), x="policy", y="stockout_days"),
                    use_container_width=True)
