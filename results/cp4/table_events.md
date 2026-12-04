# CP4 unseen event - largest observed hold-out discharge per basin

Event day = the target day with the largest observed q_target in HY2011-2017 (chosen from the observations only; the event is identified by its date, not named). Forecasts issued 2 days earlier (end of day t, target t+2). RF / LSTM = mean of 3 seeds [seed min-max]. Relative error = 100 (pred − obs) / obs. Alert = forecast > threshold (thresholds from HY1982-2010).

| Basin | Peak date | Obs. peak [m3/s] | Q95 / Q99 [m3/s] | Model | Forecast [m3/s] | Rel. error [%] | Alert Q95 | Alert Q99 |
|---|---|---|---|---|---|---|---|---|
| 533 Isel at Bruehl | 2014-07-31 | 180.7 | 63.6 / 86.2 | Persistence | 39.7 | -78.1 | no | no |
| 533 Isel at Bruehl | 2014-07-31 | 180.7 | 63.6 / 86.2 | RF-A (matched) | 43.1 [42.4-43.8] | -76.2 | no | no |
| 533 Isel at Bruehl | 2014-07-31 | 180.7 | 63.6 / 86.2 | LSTM v1 | 42.9 [42.0-44.3] | -76.2 | no | no |
| 332 Traisen at Windpassing | 2014-05-16 | 401.0 | 34.1 / 64.9 | Persistence | 12.2 | -97.0 | no | no |
| 332 Traisen at Windpassing | 2014-05-16 | 401.0 | 34.1 / 64.9 | RF-A (matched) | 14.9 [14.5-15.3] | -96.3 | no | no |
| 332 Traisen at Windpassing | 2014-05-16 | 401.0 | 34.1 / 64.9 | LSTM v1 | 16.8 [16.1-17.4] | -95.8 | no | no |
| 195 Aschach at Kropfmuehle | 2011-01-14 | 117.2 | 13.0 / 35.7 | Persistence | 3.2 | -97.2 | no | no |
| 195 Aschach at Kropfmuehle | 2011-01-14 | 117.2 | 13.0 / 35.7 | RF-A (matched) | 12.7 [12.4-12.9] | -89.2 | no | no |
| 195 Aschach at Kropfmuehle | 2011-01-14 | 117.2 | 13.0 / 35.7 | LSTM v1 | 7.3 [4.8-9.9] | -93.8 | no | no |
