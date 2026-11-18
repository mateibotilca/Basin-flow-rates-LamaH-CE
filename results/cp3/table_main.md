# CP3 main table - LSTM v1 vs. baselines (development HY1982-2010, 6 blocked folds)

Value [90 % HY-bootstrap interval]. RF and LSTM: mean of 3 seeds; all models scored on the same days and fitted on the same training days. Best per basin and metric in bold (ties at 2 decimals all bold). Δ = paired bootstrap of LSTM − RF.

| Basin | Model | NSE | CSI@Q95 | CSI@Q99 |
|---|---|---|---|---|
| 533 Isel at Bruehl | Persistence | 0.80 [0.76, 0.83] | 0.37 [0.32, 0.41] | 0.15 [0.10, 0.20] |
| 533 Isel at Bruehl | Climatology | 0.75 [0.72, 0.78] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| 533 Isel at Bruehl | RF-A (matched) | **0.89** [0.87, 0.91] | 0.45 [0.41, 0.50] | **0.18** [0.11, 0.24] |
| 533 Isel at Bruehl | LSTM v1 | **0.89** [0.87, 0.91] | **0.47** [0.41, 0.52] | 0.10 [0.03, 0.17] |
| 533 Isel at Bruehl | Δ LSTM − RF | +0.00 [-0.00, +0.01] | +0.01 [-0.01, +0.03] | -0.07 [-0.16, +0.02] |
| 332 Traisen at Windpassing | Persistence | 0.11 [-0.02, 0.26] | 0.33 [0.26, 0.39] | **0.17** [0.10, 0.24] |
| 332 Traisen at Windpassing | Climatology | 0.05 [0.01, 0.09] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| 332 Traisen at Windpassing | RF-A (matched) | **0.43** [0.37, 0.50] | **0.38** [0.32, 0.43] | 0.12 [0.07, 0.16] |
| 332 Traisen at Windpassing | LSTM v1 | 0.41 [0.35, 0.49] | 0.37 [0.31, 0.43] | 0.10 [0.04, 0.15] |
| 332 Traisen at Windpassing | Δ LSTM − RF | -0.02 [-0.03, -0.00] | -0.01 [-0.02, +0.01] | -0.03 [-0.07, +0.02] |
| 195 Aschach at Kropfmuehle | Persistence | -0.18 [-0.34, -0.01] | 0.21 [0.18, 0.25] | **0.06** [0.01, 0.12] |
| 195 Aschach at Kropfmuehle | Climatology | 0.06 [0.04, 0.08] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| 195 Aschach at Kropfmuehle | RF-A (matched) | **0.26** [0.22, 0.31] | 0.22 [0.18, 0.26] | 0.00 [0.00, 0.00] |
| 195 Aschach at Kropfmuehle | LSTM v1 | **0.26** [0.21, 0.31] | **0.25** [0.21, 0.29] | 0.03 [0.00, 0.09] |
| 195 Aschach at Kropfmuehle | Δ LSTM − RF | -0.00 [-0.01, +0.01] | +0.02 [+0.01, +0.04] | +0.03 [+0.00, +0.07] |

**Seed spread** (min-max of the pooled metric over seeds)

| Basin | Model | NSE | CSI@Q95 | CSI@Q99 |
|---|---|---|---|---|
| 533 | RF-A (matched) | 0.889-0.890 | 0.451-0.456 | 0.171-0.182 |
| 533 | LSTM v1 | 0.890-0.893 | 0.461-0.469 | 0.083-0.130 |
| 332 | RF-A (matched) | 0.425-0.430 | 0.373-0.378 | 0.119-0.136 |
| 332 | LSTM v1 | 0.402-0.418 | 0.358-0.379 | 0.067-0.112 |
| 195 | RF-A (matched) | 0.261-0.266 | 0.222-0.223 | 0.000-0.000 |
| 195 | LSTM v1 | 0.255-0.266 | 0.246-0.248 | 0.017-0.042 |

**Peak bias** on days with observed flow above Q99 [%] (negative = peaks under-predicted)

| Basin | Persistence | Climatology | RF-A (matched) | LSTM v1 | obs. days |
|---|---|---|---|---|---|
| 533 | -27.6 [-31.8, -23.5] | -52.1 [-53.8, -49.7] | -30.8 [-34.1, -26.8] | -31.5 [-35.3, -27.2] | 103 |
| 332 | -50.1 [-62.4, -40.4] | -85.5 [-87.5, -83.3] | -63.4 [-69.0, -58.7] | -65.0 [-70.9, -59.7] | 109 |
| 195 | -73.2 [-83.6, -62.4] | -89.9 [-90.8, -88.8] | -78.7 [-82.3, -74.9] | -77.6 [-81.7, -73.3] | 106 |

Days scored per basin: 533 10499, 332 10499, 195 10499. Q95 / Q99 = 95th / 99th percentile of daily discharge (exceeded on ~5 % / ~1 % of days), computed on the training years of each fold. n/a = undefined (no alert issued).
