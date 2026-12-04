# CP4 pivot / continue check (pre-registered in configs/cp4.yaml)

Criteria committed before the hold-out run. Point = mean over seeds (full precision); intervals = 90 % bootstrap over hydrological years. Numbers read from results/cp4/holdout_H7.csv, results/cp4/ablation_H7.csv and results/cp3/results_v1_H7.csv.

| Criterion | Result | Action |
|---|---|---|
| D1 | PASS | Continue with RF as the twin's model. |
| D1_lstm | FAIL | LSTM is kept as a comparison only, with no further development. |
| D2 | FAIL | Operational alert set at Q95 (pre-alert); Q99 is still reported but not used as the alert threshold. |
| D3a | PASS | The twin is framed as needing a precipitation forecast. |
| D3b | PASS | Peaks stay under-predicted even with perfect future meteo: list model / loss options for CP5/CP6 with a time cost (not implemented). |
| D4 | FAIL | No transfer advantage shown for the LSTM on the unseen zone. |

## D1 - Main model (hold-out): **PASS** (2 of 3 basins, need >= 2)

| Basin | Numbers used | Condition met |
|---|---|---|
| 533 | NSE: rf 0.878 > persistence 0.769 -> yes; CSI_Q95: rf 0.308 >= persistence 0.256 -> yes | yes |
| 332 | NSE: rf 0.280 > persistence -0.038 -> yes; CSI_Q95: rf 0.269 >= persistence 0.235 -> yes | yes |
| 195 | NSE: rf 0.226 > persistence -0.236 -> yes; CSI_Q95: rf 0.175 >= persistence 0.192 -> no | no |

**Action:** Continue with RF as the twin's model.

## D1_lstm - LSTM kept for development? (hold-out): **FAIL** (1 of 3 basins, need >= 2)

| Basin | Numbers used | Condition met |
|---|---|---|
| 533 | Δ NSE -0.002 [-0.005, +0.002] -> no; Δ CSI_Q95 +0.047 [+0.015, +0.077] -> yes | yes |
| 332 | Δ NSE -0.008 [-0.018, +0.012] -> no; Δ CSI_Q95 +0.000 [-0.029, +0.032] -> no | no |
| 195 | Δ NSE -0.012 [-0.025, +0.003] -> no; Δ CSI_Q95 +0.007 [-0.029, +0.043] -> no | no |

**Action:** LSTM is kept as a comparison only, with no further development.

## D2 - Alert level (decided on dev folds; hold-out reported): **FAIL** (1 of 3 basins, need >= 2)

| Basin | Numbers used | Condition met |
|---|---|---|
| 533 | CSI_Q99: rf 0.178 > persistence 0.151 -> yes | yes |
| 332 | CSI_Q99: rf 0.124 > persistence 0.172 -> no | no |
| 195 | CSI_Q99: rf 0.000 > persistence 0.060 -> no | no |

**Action:** Operational alert set at Q95 (pre-alert); Q99 is still reported but not used as the alert threshold.
*Note:* Dev-fold numbers were already known from CP3: not a blind test. If the hold-out disagrees, the disagreement is reported and the dev-fold decision stays (29 years vs. 7).

Hold-out (reported, does not change the decision):

| Basin | Numbers used | Condition met |
|---|---|---|
| 533 | CSI_Q99: rf 0.269 > persistence 0.120 -> yes | yes |
| 332 | CSI_Q99: rf 0.033 > persistence 0.111 -> no | no |
| 195 | CSI_Q99: rf 0.000 > persistence 0.042 -> no | no |

Hold-out agrees with the dev-fold decision (1 of 3 basins on the hold-out).


## D3a - Input bottleneck: future precipitation (ablation, dev folds): **PASS** (3 of 3 basins, need >= 2)

| Basin | Numbers used | Condition met |
|---|---|---|
| 533 | Δ CSI_Q99 +0.025 [-0.022, +0.076] -> no; Δ abs_peak_bias_Q99 -2.880 [-3.895, -2.000] -> yes | yes |
| 332 | Δ CSI_Q99 +0.148 [+0.081, +0.228] -> yes; Δ abs_peak_bias_Q99 -18.124 [-23.828, -13.450] -> yes | yes |
| 195 | Δ CSI_Q99 +0.133 [+0.076, +0.190] -> yes; Δ abs_peak_bias_Q99 -22.526 [-25.734, -19.100] -> yes | yes |

**Action:** The twin is framed as needing a precipitation forecast.

## D3b - Model / loss bottleneck (ablation, dev folds): **PASS** (3 of 3 basins, need >= 2)

| Basin | Numbers used | Condition met |
|---|---|---|
| 533 | peak bias with perfect_meteo -27.9 % [-31.4, -24.0] -> yes | yes |
| 332 | peak bias with perfect_meteo -45.3 % [-50.7, -39.9] -> yes | yes |
| 195 | peak bias with perfect_meteo -56.2 % [-60.5, -51.4] -> yes | yes |

**Action:** Peaks stay under-predicted even with perfect future meteo: list model / loss options for CP5/CP6 with a time cost (not implemented).

## D4 - Zone transfer (basin 569, hold-out, informative): **FAIL** (0 of 1 basins, need >= 1)

| Basin | Numbers used | Condition met |
|---|---|---|
| 569 | NSE: lstm 0.430 > persistence 0.449 -> no; CSI_Q95: lstm 0.306 >= persistence 0.470 -> no | no |

**Action:** No transfer advantage shown for the LSTM on the unseen zone.

