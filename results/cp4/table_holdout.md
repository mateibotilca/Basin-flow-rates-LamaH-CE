# CP4 hold-out - unseen years HY2011-2017 (trained once on HY1982-2010)

Value [90 % bootstrap interval over the 7 hold-out hydrological years]; (CV x) = CP3 cross-validation value of the same model and metric (results/cp3/results_v1_H7.csv). RF and LSTM: mean of 3 seeds. All models scored on the same days, fitted on the same training days (the LSTM's). Best per basin in bold (peak bias: closest to 0). Δ = paired bootstrap.

## Unseen years (training basins)

| Basin | Model | NSE | CSI@Q95 | CSI@Q99 | peak bias [%] |
|---|---|---|---|---|---|
| 533 Isel at Bruehl | Persistence | 0.77 [0.71, 0.82] (CV 0.80) | 0.26 [0.16, 0.33] (CV 0.37) | 0.12 [0.02, 0.25] (CV 0.15) | **-28.4** [-38.0, -19.0] (CV -27.6) |
| 533 Isel at Bruehl | Climatology | 0.77 [0.72, 0.81] (CV 0.75) | 0.00 [0.00, 0.00] (CV 0.00) | 0.00 [0.00, 0.00] (CV 0.00) | -50.1 [-54.5, -45.4] (CV -52.1) |
| 533 Isel at Bruehl | RF-A (matched) | **0.88** [0.84, 0.91] (CV 0.89) | 0.31 [0.21, 0.38] (CV 0.45) | **0.27** [0.00, 0.48] (CV 0.18) | -30.4 [-36.9, -22.9] (CV -30.8) |
| 533 Isel at Bruehl | LSTM v1 | **0.88** [0.84, 0.91] (CV 0.89) | **0.36** [0.24, 0.44] (CV 0.47) | 0.25 [0.04, 0.43] (CV 0.10) | -29.2 [-36.4, -21.8] (CV -31.5) |
| 533 Isel at Bruehl | Δ LSTM − RF | -0.00 [-0.00, +0.00] | +0.05 [+0.02, +0.08] | -0.02 [-0.06, +0.03] | +1.3 [-1.1, +4.1] |
| 533 Isel at Bruehl | Δ RF − persistence | +0.11 [+0.09, +0.14] | +0.05 [+0.02, +0.08] | +0.15 [-0.01, +0.26] | -2.0 [-5.3, +1.9] |
| 332 Traisen at Windpassing | Persistence | -0.04 [-0.22, 0.27] (CV 0.11) | 0.23 [0.14, 0.31] (CV 0.33) | **0.11** [0.00, 0.18] (CV 0.17) | **-51.0** [-79.3, -37.6] (CV -50.1) |
| 332 Traisen at Windpassing | Climatology | -0.01 [-0.07, 0.03] (CV 0.05) | 0.00 [0.00, 0.00] (CV 0.00) | 0.00 [0.00, 0.00] (CV 0.00) | -85.7 [-89.2, -82.1] (CV -85.5) |
| 332 Traisen at Windpassing | RF-A (matched) | **0.28** [0.19, 0.42] (CV 0.43) | **0.27** [0.15, 0.35] (CV 0.38) | 0.03 [0.00, 0.10] (CV 0.12) | -73.0 [-77.9, -68.4] (CV -63.4) |
| 332 Traisen at Windpassing | LSTM v1 | 0.27 [0.17, 0.43] (CV 0.41) | **0.27** [0.14, 0.36] (CV 0.37) | 0.00 [0.00, 0.00] (CV 0.10) | -73.9 [-80.5, -68.0] (CV -65.0) |
| 332 Traisen at Windpassing | Δ LSTM − RF | -0.01 [-0.02, +0.01] | +0.00 [-0.03, +0.03] | -0.03 [-0.10, +0.00] | -0.9 [-2.8, +0.6] |
| 332 Traisen at Windpassing | Δ RF − persistence | +0.32 [+0.15, +0.42] | +0.03 [-0.01, +0.09] | -0.08 [-0.14, +0.00] | -22.0 [-37.5, +2.4] |
| 195 Aschach at Kropfmuehle | Persistence | -0.24 [-0.47, -0.06] (CV -0.18) | **0.19** [0.10, 0.27] (CV 0.21) | **0.04** [0.00, 0.07] (CV 0.06) | **-77.9** [-87.9, -70.7] (CV -73.2) |
| 195 Aschach at Kropfmuehle | Climatology | -0.01 [-0.11, 0.04] (CV 0.06) | 0.00 [0.00, 0.00] (CV 0.00) | 0.00 [0.00, 0.00] (CV 0.00) | -90.2 [-91.5, -89.3] (CV -89.9) |
| 195 Aschach at Kropfmuehle | RF-A (matched) | **0.23** [0.15, 0.28] (CV 0.26) | 0.17 [0.08, 0.24] (CV 0.22) | 0.00 [0.00, 0.00] (CV 0.00) | -83.8 [-87.4, -80.8] (CV -78.7) |
| 195 Aschach at Kropfmuehle | LSTM v1 | 0.21 [0.13, 0.27] (CV 0.26) | 0.18 [0.09, 0.28] (CV 0.25) | 0.00 [0.00, 0.00] (CV 0.03) | -85.1 [-90.4, -81.0] (CV -77.6) |
| 195 Aschach at Kropfmuehle | Δ LSTM − RF | -0.01 [-0.02, +0.00] | +0.01 [-0.03, +0.04] | +0.00 [+0.00, +0.00] | -1.3 [-3.2, -0.1] |
| 195 Aschach at Kropfmuehle | Δ RF − persistence | +0.46 [+0.34, +0.63] | -0.02 [-0.04, -0.00] | -0.04 [-0.07, +0.00] | -5.9 [-13.4, +1.9] |

Days scored and exceedance days in the hold-out (thresholds from the training years):

| Basin | days | days > Q95 | days > Q99 | Q95 [m3/s] | Q99 [m3/s] | LSTM < 0 (per seed) |
|---|---|---|---|---|---|---|
| 533 | 2557 | 113 | 28 | 63.60 | 86.21 | 0, 0, 0 |
| 332 | 2557 | 100 | 30 | 34.06 | 64.93 | 1, 1, 1 |
| 195 | 2557 | 93 | 25 | 12.99 | 35.72 | 1, 0, 2 |
| 569 | 2557 | 211 | 34 | 65.84 | 122.38 | 0, 0, 0 |

With 7 years and few days above Q99, hold-out CSI@Q99 and peak bias are indicative only: the intervals are wide and one large event can dominate a year-bootstrap.

## Unseen zone: basin 569 Gail at Noetsch (not in the LSTM training basins), HY2011-2017

The LSTM was trained on 533, 332 and 195 only. Local RF-A is trained on this site's own HY1982-2010 record: an upper reference, **not** an unseen-zone model (RF-A uses the gauge's own discharge in m3/s and cannot be moved between basins). Persistence, climatology and thresholds use the site's own HY1982-2010 record.

| Basin | Model | NSE | CSI@Q95 | CSI@Q99 | peak bias [%] |
|---|---|---|---|---|---|
| 569 Gail at Noetsch | Persistence | 0.45 [0.34, 0.53] | 0.47 [0.29, 0.56] | 0.21 [0.04, 0.35] | **-34.5** [-60.0, -23.6] |
| 569 Gail at Noetsch | Climatology | 0.09 [-0.02, 0.15] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | -81.6 [-82.2, -80.9] |
| 569 Gail at Noetsch | LSTM v1 | 0.43 [0.34, 0.53] | 0.31 [0.09, 0.44] | 0.00 [0.00, 0.00] | -71.4 [-75.3, -67.1] |
| 569 Gail at Noetsch | Local RF-A (site seen) | **0.61** [0.54, 0.67] | **0.52** [0.33, 0.61] | **0.27** [0.07, 0.37] | -50.2 [-64.6, -43.7] |
| 569 Gail at Noetsch | Δ LSTM − persistence | -0.02 [-0.11, +0.07] | -0.16 [-0.27, -0.07] | -0.21 [-0.35, -0.04] | -36.9 [-47.4, -13.3] |
| 569 Gail at Noetsch | Δ LSTM − local RF | -0.19 [-0.24, -0.12] | -0.22 [-0.33, -0.11] | -0.27 [-0.37, -0.07] | -21.2 [-26.1, -8.7] |

Static attributes of the zone basin vs. the training-basin range (outside = the LSTM extrapolates in that attribute):

| attribute | zone | training min | training max | inside |
|---|---|---|---|---|
| area_calc | 907.917 | 312.766 | 729.386 | **no** |
| elev_mean | 1341 | 434 | 2259 | yes |
| slope_mean | 334 | 60 | 402 | yes |
| strm_dens | 0.85 | 0.42 | 0.65 | **no** |
| forest_fra | 0.594 | 0.137 | 0.744 | yes |
| glac_fra | 0 | 0 | 0.076 | yes |

Q95 / Q99 = 95th / 99th percentile of daily discharge (exceeded on ~5 % / ~1 % of days), training years HY1982-2010. Peak bias = 100 (Σ pred − Σ obs) / Σ obs on days with obs > Q99 [%] (negative = peaks under-predicted). n/a = undefined (no alert issued).
