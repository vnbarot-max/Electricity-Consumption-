Code used for Section VIII of the chapter (single CPU core, scikit-learn/NumPy/SciPy).
Run order (put electricity_hourly_dataset.tsf path in common.py):
  python3 base.py      # seasonal naive, OLS, ridge (pooled + per-series)  -> res_base.pkl
  python3 ml.py        # pooled random forest, gradient boosting, MLP      -> res_ml.pkl
  python3 rf_ps.py     # per-series random forest                          -> res_rfps.pkl
  python3 analyze.py   # metrics, bands, Wilcoxon+Holm, costs              -> results.json
Not included: LSTM, GRU, TCN, Transformer (need GPU / PyTorch).
