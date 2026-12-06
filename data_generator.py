"""Synthetic hospital pharmacy data -> SQLite (data/pharmacy.db) + CSVs.

Tables
  items        item master (VED class, cost, lead time, shelf life, seasonality)
  consumption  daily dispensing per item (weekly + annual seasonality + outbreak shock)
  batches      current on-hand stock by batch with expiry dates
"""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
DAYS = 730
END_DATE = pd.Timestamp("2026-11-23")          # last day of history; "today" = next day
OUT = Path("data")
OUTBREAK_CATS = {"Antibiotic", "Respiratory", "Analgesic", "IV Fluids"}
PROBLEM_ITEMS = {"Artesunate inj", "Oxytocin 10IU amp", "Multivitamin syrup",
                 "Povidone iodine 500ml", "Midazolam inj"}   # deliberately overstocked / short-dated

COLS = ["name", "category", "ved", "unit_cost", "base_daily", "lead_mean", "lead_sd", "shelf_life", "season"]
CATALOG = [
    ("Paracetamol 500mg tab", "Analgesic", "E", 0.8, 900, 5, 1, 720, "flu"),
    ("Amoxicillin 500mg cap", "Antibiotic", "V", 6, 260, 6, 2, 540, "flu"),
    ("Azithromycin 500mg tab", "Antibiotic", "V", 22, 120, 6, 2, 540, "flu"),
    ("Ceftriaxone 1g inj", "Antibiotic", "V", 45, 150, 7, 2, 360, "flu"),
    ("Meropenem 1g inj", "Antibiotic", "V", 320, 25, 10, 3, 540, "flat"),
    ("Piperacillin-Tazobactam 4.5g inj", "Antibiotic", "V", 180, 30, 9, 3, 540, "flat"),
    ("Vancomycin 1g inj", "Antibiotic", "V", 150, 28, 9, 3, 540, "flat"),
    ("Doxycycline 100mg", "Antibiotic", "E", 3.5, 150, 6, 2, 540, "monsoon"),
    ("Insulin Regular 40IU vial", "Antidiabetic", "V", 150, 40, 7, 2, 240, "flat"),
    ("Metformin 500mg", "Antidiabetic", "E", 1.2, 600, 5, 1, 720, "flat"),
    ("Atorvastatin 10mg", "Cardiac", "E", 2.5, 500, 5, 1, 720, "flat"),
    ("Amlodipine 5mg", "Cardiac", "E", 1.5, 550, 5, 1, 720, "flat"),
    ("Furosemide inj", "Cardiac", "V", 6, 90, 5, 1, 540, "flat"),
    ("Enoxaparin 40mg inj", "Anticoagulant", "V", 260, 35, 8, 3, 540, "flat"),
    ("Heparin 5000IU vial", "Anticoagulant", "V", 95, 30, 8, 3, 360, "flat"),
    ("Adrenaline 1mg amp", "Emergency", "V", 12, 50, 6, 2, 360, "flat"),
    ("Atropine amp", "Emergency", "V", 8, 30, 6, 2, 360, "flat"),
    ("Oxytocin 10IU amp", "Obstetric", "V", 18, 45, 7, 2, 180, "flat"),
    ("Salbutamol inhaler", "Respiratory", "V", 140, 40, 7, 2, 540, "flu"),
    ("Budesonide neb", "Respiratory", "E", 35, 70, 7, 2, 540, "flu"),
    ("Cough syrup", "Respiratory", "D", 48, 60, 6, 2, 360, "flu"),
    ("Normal Saline 500ml", "IV Fluids", "V", 24, 450, 4, 1, 720, "flat"),
    ("Ringer Lactate 500ml", "IV Fluids", "V", 28, 300, 4, 1, 720, "flat"),
    ("Dextrose 5% 500ml", "IV Fluids", "E", 26, 220, 4, 1, 720, "flat"),
    ("Ondansetron 4mg inj", "GI", "E", 9, 140, 6, 2, 540, "monsoon"),
    ("Pantoprazole 40mg inj", "GI", "E", 38, 160, 6, 2, 540, "flat"),
    ("ORS sachet", "GI", "E", 6, 180, 4, 1, 720, "monsoon"),
    ("Artesunate inj", "Antimalarial", "V", 85, 12, 10, 3, 360, "monsoon"),
    ("Diclofenac inj", "Analgesic", "D", 7, 120, 5, 1, 540, "flat"),
    ("Tramadol inj", "Analgesic", "E", 14, 60, 6, 2, 540, "flat"),
    ("Midazolam inj", "Anaesthesia", "V", 28, 40, 8, 2, 360, "flat"),
    ("Propofol inj", "Anaesthesia", "V", 110, 35, 8, 2, 360, "flat"),
    ("Lignocaine 2% vial", "Anaesthesia", "E", 20, 60, 6, 2, 540, "flat"),
    ("Vitamin B-complex", "Supplement", "D", 1.0, 400, 5, 1, 540, "flat"),
    ("Calcium + D3", "Supplement", "D", 2.0, 350, 5, 1, 540, "flat"),
    ("Multivitamin syrup", "Supplement", "D", 55, 40, 6, 2, 360, "flat"),
    ("Cetirizine 10mg", "Antihistamine", "D", 0.9, 300, 5, 1, 720, "flu"),
    ("Povidone iodine 500ml", "Antiseptic", "D", 95, 25, 6, 2, 720, "flat"),
    ("Hydrocortisone inj", "Steroid", "E", 30, 55, 7, 2, 540, "flat"),
    ("Human albumin 20%", "Blood Product", "V", 3400, 6, 12, 4, 365, "flat"),
]


def generate(seed: int = SEED):
    rng = np.random.default_rng(seed)
    items = pd.DataFrame(CATALOG, columns=COLS)
    items.insert(0, "item_id", [f"M{i + 1:03d}" for i in range(len(items))])

    dates = pd.date_range(end=END_DATE, periods=DAYS)
    t = np.arange(DAYS)
    doy, dow = dates.dayofyear.values, dates.dayofweek.values
    dow_f = np.array([1.15, 1.10, 1.05, 1.05, 1.00, 0.85, 0.80])[dow]      # OPD-heavy weekdays
    season = {
        "flu": 1 + 0.35 * np.cos(2 * np.pi * (doy - 15) / 365),           # winter peak
        "monsoon": 1 + 0.45 * np.cos(2 * np.pi * (doy - 240) / 365),      # Aug-Sep peak
        "flat": np.ones(DAYS),
    }
    # Outbreak shock: triangular surge, days 635-685 of 730
    ob = np.zeros(DAYS)
    s, e = DAYS - 95, DAYS - 45
    ob[s:e] = 1 - np.abs(np.arange(s, e) - (s + e) / 2) / ((e - s) / 2)

    frames = []
    for r in items.itertuples():
        mean = r.base_daily * dow_f * season[r.season] * (1 + 0.0003 * t)
        if r.category in OUTBREAK_CATS:
            mean = mean * (1 + 0.8 * ob)
        lam = mean * rng.gamma(30, 1 / 30, DAYS)                         # over-dispersion
        frames.append(pd.DataFrame({"date": dates, "item_id": r.item_id, "qty": rng.poisson(lam)}))
    consumption = pd.concat(frames, ignore_index=True)

    today = END_DATE + pd.Timedelta(days=1)
    rows = []
    for r in items.itertuples():
        problem = r.name in PROBLEM_ITEMS
        cover = rng.uniform(120, 200) if problem else rng.uniform(5, 45)
        total = int(r.base_daily * cover)
        n = int(rng.integers(1, 4))
        for j, q in enumerate(rng.dirichlet(np.ones(n)) * total):
            life = int(rng.integers(30, 120)) if problem else int(rng.integers(20, int(r.shelf_life * 0.8)))
            rows.append({"batch_id": f"{r.item_id}-B{j + 1}", "item_id": r.item_id,
                         "received_date": today - pd.Timedelta(days=int(rng.integers(5, 60))),
                         "expiry_date": today + pd.Timedelta(days=life), "qty": max(int(q), 1)})
    batches = pd.DataFrame(rows)
    return items, consumption, batches


def save(items, consumption, batches):
    OUT.mkdir(exist_ok=True)
    with sqlite3.connect(OUT / "pharmacy.db") as con:
        items.to_sql("items", con, if_exists="replace", index=False)
        consumption.to_sql("consumption", con, if_exists="replace", index=False)
        batches.to_sql("batches", con, if_exists="replace", index=False)
    items.to_csv(OUT / "items.csv", index=False)
    consumption.to_csv(OUT / "consumption.csv", index=False)
    batches.to_csv(OUT / "batches.csv", index=False)


def load():
    with sqlite3.connect(OUT / "pharmacy.db") as con:
        items = pd.read_sql("SELECT * FROM items", con)
        cons = pd.read_sql("SELECT * FROM consumption", con, parse_dates=["date"])
        batches = pd.read_sql("SELECT * FROM batches", con, parse_dates=["received_date", "expiry_date"])
    return items, cons, batches


if __name__ == "__main__":
    save(*generate())
    print("Data generated in", OUT.resolve())
