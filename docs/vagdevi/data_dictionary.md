# AirDrift: Data Dictionary and Leakage Checklist

*Owner: Vagdevi (Gate E0). Source: UCI Beijing Multi-Site Air Quality, dataset 501 (Chen, 2017), doi:10.24432/C5RK5G.*

## 1. Dataset overview (from `src/data_audit.py`)

| Item | Value |
|---|---|
| Stations | 12 (Aotizhongxin, Changping, Dingling, Dongsi, Guanyuan, Gucheng, Huairou, Nongzhanguan, Shunyi, Tiantan, Wanliu, Wanshouxigong) |
| Time range | 2013-03-01 00:00 to 2017-02-28 23:00, hourly |
| Rows | 420,768 (35,064 per station), matches the published count |
| Missing hours (no row) | 0 |
| Duplicate station-hours | 0 |
| Usable forecast examples | 396,694 (94.3%); PM2.5 present at t+1, t, t-1, t-3 and t-24 |

Every station has a complete hourly timeline. Missing data appears as empty values inside rows, not as missing rows.

## 2. Raw columns

Availability: "at t" means the value is measured during hour t and is assumed known when the forecast for t+1 is issued (primary setting).

| Column | Meaning | Unit / type | Missing (all stations) | Use in AirDrift | Available at forecast time? |
|---|---|---|---|---|---|
| `No` | Row number in the source file | integer | 0 | **Exclude**: an index, not a measurement | n/a |
| `year` | Year of the reading | integer | 0 | **Exclude as a raw feature**: the locked test is in later years, so a year feature would extrapolate; used only to build timestamps and splits | n/a |
| `month`, `day`, `hour` | Calendar time of the reading | integers | 0 | Build the timestamp, cyclical hour-of-day and day-of-year features | Yes (known in advance) |
| `PM2.5` | Fine particulate matter | µg/m³ | 8,739 (2.08%) | **Target at t+1**; current value and lags as features | At t: yes. At t+1: **never a feature** |
| `PM10` | Coarse particulate matter | µg/m³ | 6,449 (1.53%) | Co-pollutant feature | At t |
| `SO2` | Sulphur dioxide | µg/m³ | 9,021 (2.14%) | Co-pollutant feature | At t |
| `NO2` | Nitrogen dioxide | µg/m³ | 12,116 (2.88%) | Co-pollutant feature | At t |
| `CO` | Carbon monoxide | µg/m³ | 20,701 (4.92%) | Co-pollutant feature (most missing) | At t |
| `O3` | Ozone | µg/m³ | 13,277 (3.16%) | Co-pollutant feature | At t |
| `TEMP` | Temperature | °C | 398 (0.09%) | Weather feature | At t |
| `PRES` | Air pressure | hPa | 393 (0.09%) | Weather feature | At t |
| `DEWP` | Dew point temperature | °C | 403 (0.10%) | Weather feature | At t |
| `RAIN` | Precipitation | mm | 390 (0.09%) | Weather feature | At t |
| `wd` | Wind direction | category, 16 compass points (N, NNE, ..., NNW) | 1,822 (0.43%) | Weather feature; encoding to agree (one-hot, or angle as sin/cos) | At t |
| `WSPM` | Wind speed | m/s | 318 (0.08%) | Weather feature | At t |
| `station` | Monitoring station name | category (12 values) | 0 | One-hot station identifier | Yes (fixed) |

## 3. Engineered features and target

| Name | Definition | Notes |
|---|---|---|
| `target` | PM2.5 at the **same station** at exactly **t+1 hour** | Never imputed; rows with a missing target are excluded |
| `pm25_lag1`, `pm25_lag3`, `pm25_lag24` | PM2.5 at t-1, t-3, t-24 clock hours, same station | Built on the hourly grid, never "previous row after a gap"; rows with a missing lag are excluded |
| `hour_sin`, `hour_cos` | sin/cos of 2*pi*hour/24 | Makes 23:00 and 00:00 close |
| `doy_sin`, `doy_cos` | sin/cos of 2*pi*day_of_year/365.25 | Seasonal cycle without a year trend |
| `station_*` | One-hot station columns | Fitted on training data |

## 4. Leakage checklist

| # | Rule | Why | Status |
|---|---|---|---|
| L1 | The target is PM2.5 at t+1; no feature may use any value after hour t | Using the future would fake accuracy | To check in Princy's feature code |
| L2 | Lags use exact clock hours on a complete station-hour grid | A "previous row" after a gap would be the wrong hour | Grid is complete (0 missing hours), so the risk is low; still test it |
| L3 | Splits are made on the **target** timestamp (t+1) | An example at 23:00 on the last day belongs with its target's period | To implement |
| L4 | Purge up to 25 hours at block boundaries | Lags reach 24 hours back and the target 1 hour ahead, so neighbouring blocks share hours | To implement; record the number of removed rows |
| L5 | Imputation, encoding and scaling are fitted on the **training part only** | Statistics from validation/test rows would leak | To implement in pipelines |
| L6 | The target is never imputed | An imputed target is not a real observation | Agreed |
| L7 | `No` and raw `year` are not used as features | Index/trend leakage and extrapolation to the test years | Agreed |
| L8 | The locked test (Jul 2016 to Feb 2017) is used exactly once, after the freeze | Tuning on the test inflates results | Process rule |

## 5. Two forecast-time settings

| Setting | Features allowed | Purpose |
|---|---|---|
| **Primary** | All measurements of hour t, plus lags t-1, t-3, t-24 | Main experiments |
| **Strict-latency** | Only measurements up to t-1 (current-hour pollutants and weather removed) | Sensitivity check: do the conclusions change if hour-t data arrive late? |

## 6. Open decisions (to agree with Princy)

1. Wind direction encoding: one-hot (16 columns) or angle with sin/cos.
2. Imputation method for features, for example the training median per station.
3. Whether to drop rows with any missing feature instead of imputing (simpler, but loses more data, especially for CO).
