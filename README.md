# MediStock - Hospital Pharmacy Inventory Optimizer

Forecast-driven replenishment and expiry-risk control for a hospital pharmacy.
Predicts demand, sets safety stock / reorder points / EOQ per item, and flags batches likely to expire unused (FEFO).

## Run
```bash
pip install -r requirements.txt
python data_generator.py     # synthetic data -> data/pharmacy.db (SQLite) + CSVs
python pipeline.py           # full analysis -> outputs/*.csv  (about 1-2 min)
streamlit run app.py         # dashboard
```

## Structure
| File | Purpose |
|---|---|
| `data_generator.py` | 40 drugs, 730 days of dispensing (weekly + flu/monsoon seasonality + outbreak shock), current batches with expiry |
| `classify.py` | ABC (value) x VED (criticality); service-level target per VED (V 99%, E 95%, D 90%) |
| `forecasting.py` | Moving average vs Holt-Winters vs LightGBM (global, scale-free); WAPE / weekly MAPE |
| `replenishment.py` | Safety stock, reorder point, EOQ, stock-out probability, "order today" table |
| `expiry.py` | FEFO expiry-risk probability per batch + recommended action |
| `simulate.py` | 180-day before/after backtest (fixed min-max vs optimized policy) |
| `pipeline.py` | Runs everything, writes `outputs/` |
| `app.py` | Streamlit dashboard |

## Formulas
- Safety stock = z x sqrt(L x sigma_d^2 + d^2 x sigma_L^2)
- Reorder point = d x L + safety stock
- EOQ = sqrt(2DS / hc), clipped to 7 days .. min(35% of shelf life, 45 days) of demand
- Expiry risk: demand until expiry ~ Normal(forecast sum, sigma_d x sqrt(days)); FEFO means a batch is consumed only after earlier-expiring batches.

## Notes and limitations
- Data is synthetic. Replace `data_generator.load()` with a hospital HIS/ERP extract to use real data.
- Expiry write-off is 0 in the backtest for both policies: shelf lives are long compared with 30-day order cover. The expiry module targets legacy overstock (see `outputs/expiry_risk.csv`).
- The optimized policy buys higher service for Vital items with a modest increase in average inventory.
