# CP4 source ablation - RF-A, development HY1982-2010 (6 blocked folds, matched CP3 protocol)

Δ = variant − full, paired bootstrap over hydrological years [90 % interval]; RF mean of 3 seeds. Peak bias in percentage points (pp); negative Δ peak bias = peaks more under-predicted.

**Reference (`full` = CP3 matched RF):**

| Basin | NSE | CSI@Q95 | CSI@Q99 | peak bias [%] |
|---|---|---|---|---|
| 533 Isel at Bruehl | 0.89 [0.87, 0.91] | 0.45 [0.41, 0.50] | 0.18 [0.11, 0.24] | -30.8 [-34.1, -26.8] |
| 332 Traisen at Windpassing | 0.43 [0.37, 0.50] | 0.38 [0.32, 0.43] | 0.12 [0.07, 0.16] | -63.4 [-69.0, -58.7] |
| 195 Aschach at Kropfmuehle | 0.26 [0.22, 0.31] | 0.22 [0.18, 0.26] | 0.00 [0.00, 0.00] | -78.7 [-82.3, -74.9] |

**Main block - sources removed:**

| Basin | Variant | Δ NSE | Δ CSI@Q95 | Δ CSI@Q99 | Δ peak bias [pp] |
|---|---|---|---|---|---|
| 533 Isel at Bruehl | `no_meteo` | -0.03 [-0.04, -0.02] | -0.10 [-0.13, -0.07] | -0.17 [-0.22, -0.10] | -6.3 [-7.6, -5.0] |
| 533 Isel at Bruehl | `no_forcing` | -0.02 [-0.02, -0.01] | -0.07 [-0.10, -0.04] | -0.11 [-0.18, -0.04] | -2.7 [-3.8, -1.7] |
| 533 Isel at Bruehl | `no_states` | -0.00 [-0.01, -0.00] | -0.01 [-0.03, +0.01] | -0.03 [-0.05, -0.01] | -2.0 [-2.8, -1.2] |
| 533 Isel at Bruehl | `no_upstream` | +0.00 [-0.00, +0.00] | +0.00 [-0.01, +0.01] | -0.06 [-0.10, -0.02] | -0.8 [-1.2, -0.3] |
| 533 Isel at Bruehl | `no_own_q` | -0.00 [-0.01, -0.00] | -0.00 [-0.01, +0.01] | -0.03 [-0.06, -0.01] | -0.3 [-0.7, +0.1] |
| 332 Traisen at Windpassing | `no_meteo` | -0.04 [-0.05, -0.03] | -0.04 [-0.07, -0.02] | -0.03 [-0.06, -0.00] | -2.8 [-3.8, -1.9] |
| 332 Traisen at Windpassing | `no_forcing` | -0.03 [-0.04, -0.02] | -0.02 [-0.03, -0.01] | -0.03 [-0.06, -0.01] | -2.7 [-3.8, -1.5] |
| 332 Traisen at Windpassing | `no_states` | -0.00 [-0.01, -0.00] | -0.02 [-0.03, -0.01] | -0.01 [-0.02, -0.00] | -0.2 [-0.5, +0.0] |
| 332 Traisen at Windpassing | `no_upstream` | -0.01 [-0.02, -0.00] | +0.01 [-0.01, +0.02] | -0.02 [-0.03, -0.01] | -1.2 [-1.6, -0.7] |
| 332 Traisen at Windpassing | `no_own_q` | -0.01 [-0.01, -0.00] | +0.01 [+0.00, +0.02] | -0.02 [-0.04, +0.00] | -0.3 [-0.7, +0.0] |
| 195 Aschach at Kropfmuehle | `no_meteo` | -0.02 [-0.04, -0.00] | -0.01 [-0.03, +0.01] | +0.00 [+0.00, +0.00] | -2.4 [-3.6, -1.4] |
| 195 Aschach at Kropfmuehle | `no_forcing` | -0.02 [-0.02, -0.02] | -0.02 [-0.03, -0.01] | +0.00 [+0.00, +0.00] | -0.9 [-1.1, -0.5] |
| 195 Aschach at Kropfmuehle | `no_states` | -0.00 [-0.01, +0.01] | +0.02 [+0.00, +0.04] | +0.00 [+0.00, +0.00] | -1.2 [-2.4, -0.3] |
| 195 Aschach at Kropfmuehle | `no_upstream` | +0.00 [-0.00, +0.01] | +0.01 [-0.00, +0.01] | +0.00 [+0.00, +0.00] | -0.2 [-0.6, +0.1] |
| 195 Aschach at Kropfmuehle | `no_own_q` | -0.01 [-0.01, -0.00] | -0.00 [-0.01, +0.01] | +0.00 [+0.00, +0.00] | +0.1 [-0.3, +0.5] |

**Upper bound (perfect future meteo from the reanalysis; never a main result):**

| Basin | Variant | Δ NSE | Δ CSI@Q95 | Δ CSI@Q99 | Δ peak bias [pp] | Δ abs PB [pp] |
|---|---|---|---|---|---|---|
| 533 Isel at Bruehl | `perfect_meteo` | +0.02 [+0.02, +0.03] | +0.08 [+0.06, +0.09] | +0.02 [-0.02, +0.08] | +2.9 [+2.0, +3.9] | -2.9 [-3.9, -2.0] |
| 332 Traisen at Windpassing | `perfect_meteo` | +0.23 [+0.19, +0.26] | +0.11 [+0.09, +0.14] | +0.15 [+0.08, +0.23] | +18.1 [+13.5, +23.8] | -18.1 [-23.8, -13.5] |
| 195 Aschach at Kropfmuehle | `perfect_meteo` | +0.33 [+0.30, +0.35] | +0.29 [+0.26, +0.32] | +0.13 [+0.08, +0.19] | +22.5 [+19.1, +25.7] | -22.5 [-25.7, -19.1] |

Variants: `no_meteo` drops all ERA5-Land features (prec, 2m_temp_*, swe, volsw_123); `no_forcing` prec and 2m_temp_mean/min/max; `no_states` swe and volsw_123; `no_upstream` all q_up_* features; `no_own_q` the own-gauge q_target lags and dq_target_1; `perfect_meteo` adds prec and 2m_temp_mean of days t+1 and t+2. Exact columns: ablation_columns.csv. The calendar features doy_sin / doy_cos stay in every variant. Static attributes are used only by the LSTM, so they are not ablated here. 72 intervals are shown: at 90 % a few may exclude 0 by chance. Q95 / Q99 = 95th / 99th percentile of daily discharge (exceeded on ~5 % / ~1 % of days), training years of each fold; peak bias = 100 (Σ pred − Σ obs) / Σ obs on days with obs > Q99.
