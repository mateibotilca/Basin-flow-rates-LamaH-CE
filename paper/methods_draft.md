---
title: "Methods (draft, CP4)"
subtitle: "A mini digital twin for 48-hour flood alerting on three Austrian basins (LamaH-CE, daily)"
---

# 2 Methods

## 2.1 Study basins and data

We use the daily version of LamaH-CE [@klingler2021lamah; @klingler2021lamahdata], which provides
gauged discharge and basin-averaged ERA5-Land meteorology [@munozsabater2021era5land] for Central
European catchments. Three Austrian basins with contrasting regimes were selected with fixed
filters applied to all 882 gauges (Austrian gauge; LamaH-CE degree-of-impact class `u` or `l`; daily
record from 1981 with at most 1 ‰ gaps; at least one upstream gauge with an equally good record, the
upstream gauges covering 30-90 % of the area; 150-5000 km²): 533 Isel at Bruehl (alpine, nival-glacial;
518.4 km²), 332 Traisen at Windpassing (hill, pluvio-nival; 733.3 km²) and 195 Aschach at Kropfmuehle
(lowland, pluvial; 312.2 km²). Each basin has two upstream gauges, covering
67 %, 76 % and 48 % of its area. A fourth basin, 569 Gail at Noetsch (mountain, nivo-pluvial; 908.5 km²,
upstream gauges 567 and 568), was kept in reserve and is used only as an unseen zone (Section 2.5).

For every basin we read the outlet discharge, the discharge of its upstream gauges and six ERA5-Land
series averaged over the full upstream area: precipitation, 2 m air temperature (daily mean, minimum,
maximum), snow water equivalent and volumetric soil water of the 0-100 cm layer. All series are
aligned on one explicit daily UTC calendar from 1981-01-01 to 2017-12-31; missing days would be kept
as gaps, never interpolated. The outlet records of the three study basins have no missing day in this
period. LamaH-CE quality flags are kept with the data (qceq set on 111 days at 533 and 20 days at 195,
qcol on 1 day at 195); flagged days are not removed.

## 2.2 Forecasting task

A forecast is issued at the end of day *t* (24:00 UTC) and predicts the mean discharge of day *t*+2
at the outlet gauge [m³/s]. Because LamaH-CE daily values aggregate 00:00-23:59 UTC, every day-*t*
value is known at issue time, and inputs use days ≤ *t* only. No meteorological forecast is used: the
meteorology of days *t*+1 and *t*+2 enters only the perfect-forecast upper bound of the source ablation
(Section 2.8). A sample belongs to the hydrological year (HY, 1 October - 30 September, labelled by the
year in which it ends) of its target date. January-September 1981 is warm-up only (inputs, no targets).

## 2.3 Representations

**Representation A (tabular, for RF).** 30 engineered antecedent-condition features per issue date:
own-gauge discharge at lags 0-6 days and its one-day change; each upstream gauge at lags 0-2;
precipitation at lags 0-2 and its sums over the last 3, 7 and 30 days; mean temperature at lag 0 and
its 7-day mean; minimum and maximum temperature at lag 0; snow water equivalent at lag 0 and its 1- and
3-day changes; soil water at lag 0; and the sine and cosine of the day of year. All windows are trailing
(days *t*-*k*+1 … *t*).

**Representation C (sequence, for the LSTM).** The last 365 daily values (days *t*-364 … *t*) of eight
dynamic inputs: the six ERA5-Land series, the own-gauge discharge and the sum of the upstream gauges.
Six static physiographic attributes of LamaH-CE are added (catchment area, mean elevation, mean slope,
stream density, forest fraction, glacier fraction). Attributes computed from discharge or from the
full-period climate were excluded, because they contain the test years.

## 2.4 Models

All hyper-parameters were fixed before any test result was seen; no model was tuned.

- **Persistence:** the forecast for *t*+2 is the discharge of day *t*.
- **Climatology:** the mean training discharge of the target's day of year, smoothed with a 31-day
  circular moving mean (29 February mapped to day 365).
- **Random forest (RF)** [@breiman2001rf], scikit-learn implementation [@pedregosa2011sklearn], one model
  per basin on representation A: 300 trees, minimum 5 samples per leaf, 33 % of the features per split.
- **LSTM v1** [@hochreiter1997lstm]: one network for the three basins on representation C, in the
  multi-basin setting with static attributes of @kratzert2019universal, implemented with NeuralHydrology
  1.13.0 [@kratzert2022neuralhydrology] (`cudalstm`, one hidden layer of 64 units, output dropout 0.4,
  linear head on the last time step). Training: Adam, learning rate 10⁻³, batch size 256, 30 epochs,
  NSE-based loss, gradient-norm clipping at 1, CPU only. No validation period and no early stopping.
  Inputs and target are standardised with statistics of the training period and training basins only.

RF and LSTM are trained with three seeds (0, 1, 2); reported values are means over seeds, with the
seed range.

## 2.5 Evaluation protocol

**Development period (HY1982-2010).** The 29 development years are split into six blocks of
consecutive hydrological years (1982-1986, 1987-1991, 1992-1996, 1997-2001, 2002-2006, 2007-2010), and
each block is left out once. Blocked cross-validation is used instead of random splits because of
temporal autocorrelation, as recommended by @roberts2017cv. For RF, training samples whose target lies within 32 days of the test
block (longest input window + lead time) are purged. The LSTM reads 365 days of input, so its training
issue dates after a test block start only 367 days (sequence length + lead time) after the block ends,
and no training input window or target overlaps a test block. To compare models fairly, RF, climatology
and the alert thresholds are re-fitted on exactly the LSTM training days of each fold, and all models are
scored on the same 10 499 test days per basin (the first block loses 93 days per basin that have less
than 365 days of history).

**Unseen years (hold-out, HY2011-2017).** The last seven hydrological years were not used before this
checkpoint and are evaluated once, with the frozen configuration. All models are trained on HY1982-2010
(training targets up to 30 September 2010, matched training days as above) and tested on HY2011-2017.
Input windows at the start of the hold-out read HY2010 inputs, which is allowed: no hold-out target is used
for training.

**Unseen zone.** The hold-out LSTM, trained on the three study basins only, is also run on basin 569
over HY2011-2017, i.e. on an unseen basin and unseen years; basin 569 does not enter any scaler. It is
compared with persistence and climatology of that basin and with a local RF trained on the basin's own
HY1982-2010 record, which is an upper reference and not an unseen-zone model: representation A uses the
gauge's own discharge in m³/s and cannot be transferred between basins.

**Unseen event.** For each study basin, the event is the target day with the largest observed discharge
in HY2011-2017, selected from observations only; forecasts issued two days earlier are compared with it.
An alert is counted as issued for the event if the forecast made at *t*−2 (two days before the event day)
exceeds Q95 or Q99, respectively.

## 2.6 Alert thresholds

A warning is issued when the forecast for day *t*+2 exceeds the alert threshold. We use two thresholds,
Q95 and Q99, defined as the 95th and 99th percentiles of daily discharge, exceeded on about 5 % and 1 % of
days. Note that in hydrological notation Q95 usually denotes the flow exceeded 95 % of the time (a low
flow); here it denotes a high flow. Thresholds are computed on the training targets of each fold (on
HY1982-2010 for the hold-out), never on test years.

## 2.7 Metrics and uncertainty

We report the Nash-Sutcliffe efficiency, NSE [@nash1970river], and day-based alert scores from the 2×2
contingency table of forecast and observed exceedances [@jolliffe2012verification]: probability of
detection POD = H/(H+M), false alarm ratio FAR = F/(H+F) and critical success index
CSI = H/(H+M+F), with H hits, M misses and F false alarms; a score is undefined when its denominator is 0.
NSE-based calibration tends to underestimate flow variability and hence peaks [@gupta2009decomposition],
so peaks are assessed with a peak bias on the days with observed discharge above Q99:

<p class="eq">PB = 100 · Σ<sub>i</sub> (q̂<sub>i</sub> − q<sub>i</sub>) / Σ<sub>i</sub> q<sub>i</sub> &nbsp;[%], &nbsp;over the days i with q<sub>i</sub> &gt; Q99,</p>

negative when peaks are under-predicted. It is related to, but not identical with, the high-flow bias
FHV of @yilmaz2008diagnostic. Test predictions of all folds are pooled before a metric is computed.
Uncertainty is estimated with a bootstrap over whole hydrological years [@efron1993bootstrap], which
keeps the within-year autocorrelation: 1000 resamples (seed 0), 90 % percentile intervals, with the
draws of the three seeds pooled. Differences between models (e.g. LSTM − RF) are paired: both models
are evaluated on the same resampled years in every draw. With seven hold-out years and few days above
Q99, hold-out intervals for CSI@Q99 and peak bias are wide.

## 2.8 Source ablation

To see which inputs the twin relies on, RF is re-trained on the development folds with one group of
sources removed at a time, with the same seeds, folds, training days and test days as the full model:
no meteorology (all ERA5-Land features), no forcing (precipitation and temperature), no basin states
(snow water equivalent and soil water), no upstream discharge, and no own-gauge discharge. The full
model reproduces the cross-validation RF exactly. A sixth variant adds the precipitation and mean
temperature of days *t*+1 and *t*+2 from the reanalysis; this is a perfect forecast and is reported only
as an upper bound, never as a main result. Static attributes are used only by the LSTM and are not
ablated. Each variant is compared with the full model by the paired bootstrap above.

## 2.9 Pre-registered decision criteria

Before the hold-out was evaluated, the decision rules of the checkpoint were committed to the
repository (`configs/cp4.yaml`, commit a15d05a), together with the zone basin, all ablation variants
(including the own-gauge variant) and criterion D4; the file has not changed since. In short: (D1) RF remains the twin's model if, on the hold-out, it has
a higher NSE than persistence and a CSI@Q95 at least equal to persistence in at least two of three
basins; the LSTM is developed further only if LSTM − RF in NSE or CSI@Q95 is positive with a 90 % interval
excluding 0 in at least two basins. (D2) If RF does not beat persistence in CSI@Q99 in at least two
basins on the development folds, the operational alert is set at Q95 and Q99 is reported only. The
development-fold values for D2 were already known from the previous checkpoint, so D2 is not a blind
test; the hold-out values are reported next to them and confirm the decision. (D3a) If
the perfect-forecast variant improves CSI@Q99 or the absolute peak bias with an interval excluding 0 in
at least two basins, future precipitation is a limiting input; (D3b) if peaks remain under-predicted
with perfect meteorology (interval of the peak bias below 0 in at least two basins), the model or its
loss is also a limit. (D4) Transfer of the LSTM to the unseen zone is reported as informative only.

## References
