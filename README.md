# 💊 MediStock — Hospital Pharmacy Inventory Optimizer

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-FF4B4B)
![LightGBM](https://img.shields.io/badge/forecasting-LightGBM-2ea44f)
[![Live demo](https://img.shields.io/badge/live%20demo-Vercel-000000?logo=vercel)](https://medistock-ebon.vercel.app)

Forecast-driven replenishment and expiry-risk control for a hospital pharmacy.
MediStock predicts daily demand for each drug, sets **safety stock, reorder points and EOQ** by
criticality, and flags batches likely to **expire unused** under FEFO (first-expiry, first-out).

**🔗 Live dashboard: [medistock-ebon.vercel.app](https://medistock-ebon.vercel.app)**

![MediStock dashboard: KPIs and today's order list](docs/order-today.jpg)

<table>
  <tr>
    <td width="50%"><img src="docs/forecast.jpg" alt="Demand history and 90-day forecast for one drug"></td>
    <td width="50%"><img src="docs/backtest.jpg" alt="180-day backtest: baseline vs optimized policy"></td>
  </tr>
  <tr>
    <td align="center"><sub>Per-drug demand history and 90-day forecast</sub></td>
    <td align="center"><sub>180-day backtest: fixed min-max vs optimized policy</sub></td>
  </tr>
</table>

## Highlights

Results on the bundled synthetic dataset (40 drugs, 730 days of dispensing):

| | Baseline (fixed min-max) | **Optimized (forecast + SS/EOQ)** |
|---|---:|---:|
| Service level, all items | 99.71% | **99.84%** |
| Service level, Vital items | 99.37% | **99.63%** |
| Stock-out item-days (180-day backtest) | 70 | **17 (−76%)** |
| Average inventory value | ₹21.8 L | ₹22.9 L (+5%) |

Forecast accuracy on the holdout period:

| Model | WAPE | Weekly MAPE | Bias |
|---|---:|---:|---:|
| **LightGBM (global)** | **16.8%** | 9.7% | −0.1% |
| Holt-Winters | 17.7% | 9.6% | −3.6% |
| Moving average (7-day) | 19.3% | 10.5% | −3.2% |

The expiry module finds **8 batches with ≥50% expiry risk**, about **₹3.4 L of stock at risk**, and recommends an action for each one, such as a transfer or a return to the supplier.

## How it works

```
data_generator ──► classify ──► forecasting ──► replenishment ──► order_today.csv
   (SQLite)       (ABC × VED)   (MA / HW / LGBM)  (SS, ROP, EOQ)
                                      │
                                      ├──► expiry (FEFO risk) ──► expiry_risk.csv
                                      └──► simulate (180-day backtest) ──► before_after.csv
                                                                   │
                                                          app.py (Streamlit dashboard)
```

1. **Classify.** ABC by annual value × VED by criticality. Each VED class gets a service-level target: Vital 99%, Essential 95%, Desirable 90%.
2. **Forecast.** A 7-day moving average, Holt-Winters and a global, scale-free LightGBM model are compared on a holdout period. The best model drives the policy.
3. **Replenish.** Safety stock, reorder point, EOQ and stock-out probability are computed for each item. Items below their reorder point go on today's order list.
4. **Expiry risk.** For every batch, MediStock estimates the probability that it expires before it is consumed, given FEFO order and the demand forecast.
5. **Backtest.** A 180-day simulation compares a fixed min-max policy with the optimized policy.

## Quick start

```bash
git clone https://github.com/vidit-dataAS/Med-Ready-.git
cd Med-Ready-
pip install -r requirements.txt

python data_generator.py   # synthetic data -> data/pharmacy.db (SQLite) + CSVs
python pipeline.py         # full analysis -> outputs/*.csv  (about 1-2 min)
streamlit run app.py       # dashboard at http://localhost:8501
```

> Precomputed `data/` and `outputs/` are committed, so `streamlit run app.py` works right after install.

### Static web version (Vercel)

Vercel can't run Streamlit, so the live demo is a static build of the same dashboard in `public/`,
drawn with Plotly.js from `public/data.json`. After re-running the pipeline, refresh it and redeploy:

```bash
python build_web.py          # outputs/*.csv -> public/data.json
npx vercel deploy --prod     # vercel.json serves public/ with no build step
```

## Project structure

| File | Purpose |
|---|---|
| `data_generator.py` | 40 drugs and 730 days of dispensing, with weekly and flu/monsoon seasonality plus an outbreak shock. Also creates current batches with expiry dates |
| `classify.py` | ABC (value) × VED (criticality) classification and a service-level target per VED class |
| `forecasting.py` | Moving average vs Holt-Winters vs LightGBM, scored by WAPE, weekly MAPE and bias |
| `replenishment.py` | Safety stock, reorder point, EOQ, stock-out probability and the "order today" table |
| `expiry.py` | FEFO expiry-risk probability per batch, with a recommended action |
| `simulate.py` | 180-day before/after backtest of the fixed min-max and optimized policies |
| `pipeline.py` | Runs every step and writes `outputs/` |
| `app.py` | Streamlit dashboard |
| `build_web.py` | Exports outputs to `public/data.json` for the static dashboard |
| `public/index.html` | Static dashboard deployed on Vercel |

## Formulas

| Quantity | Formula |
|---|---|
| Safety stock | `SS = z · √(L·σ_d² + d²·σ_L²)` |
| Reorder point | `ROP = d · L + SS` |
| Economic order quantity | `EOQ = √(2DS / hc)`, kept between 7 days of demand and the smaller of 35% of shelf life or 45 days of demand |
| Expiry risk | Demand until expiry ~ `Normal(Σ forecast, σ_d · √days)`. Under FEFO, a batch is consumed only after the batches that expire before it |

`d`/`σ_d` are the mean and standard deviation of daily demand, `L`/`σ_L` those of lead time, `z` the service-level z-score, `D` the annual demand, `S` the ordering cost, `h` the holding rate and `c` the unit cost.

## Notes and limitations

- **The data is synthetic.** To use real data, replace `data_generator.load()` with an extract from the hospital's HIS/ERP.
- **Expiry write-off is 0 in the backtest for both policies**, because shelf lives are long compared with 30 days of order cover. The expiry module is aimed at existing overstock (see `outputs/expiry_risk.csv`).
- **The optimized policy trades a little inventory for service.** Average inventory rises by about 5%, and stock-out days for Vital items fall sharply.
