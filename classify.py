"""ABC (value) x VED (criticality) classification and service-level targets."""
import numpy as np
import pandas as pd
from scipy.stats import norm

SERVICE_LEVEL = {"V": 0.99, "E": 0.95, "D": 0.90}
CONTROL = {("A", "V"): "Tight", ("A", "E"): "Tight", ("A", "D"): "Moderate",
           ("B", "V"): "Tight", ("B", "E"): "Moderate", ("B", "D"): "Loose",
           ("C", "V"): "Moderate", ("C", "E"): "Loose", ("C", "D"): "Loose"}


def abc_ved(items: pd.DataFrame, cons: pd.DataFrame) -> pd.DataFrame:
    last = cons[cons["date"] > cons["date"].max() - pd.Timedelta(days=365)]
    df = items.set_index("item_id").join(last.groupby("item_id")["qty"].sum().rename("annual_qty"))
    df["annual_value"] = df["annual_qty"] * df["unit_cost"]
    df = df.sort_values("annual_value", ascending=False)
    share = df["annual_value"] / df["annual_value"].sum()
    prev_cum = share.cumsum() - share
    df["abc"] = np.where(prev_cum < 0.70, "A", np.where(prev_cum < 0.90, "B", "C"))
    df["service_level"] = df["ved"].map(SERVICE_LEVEL)
    df["z"] = norm.ppf(df["service_level"])
    df["control"] = [CONTROL[(a, v)] for a, v in zip(df["abc"], df["ved"])]
    return df.reset_index()
