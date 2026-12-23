# IDF Curves for Thiruvananthapuram District

Rainfall frequency analysis and Intensity-Duration-Frequency (IDF)
curves for rain gauge stations in Thiruvananthapuram, Kerala.
M.Tech Engineering Hydrology microproject, College of Engineering Trivandrum.

## Method
- Annual maximum rainfall for 1, 2, 3, 6, 12 and 24 h durations
- Gumbel (EV-1) analysis for Vamanapuram (10 years of data)
- Index-flood regional growth factor for 5 short-record telemetry stations
- IDF equation `i = K*T^a / (t + b)^n` fitted by non-linear least squares
- Return periods: 25, 50, 100 and 150 years

## Run
```bash
pip install -r requirements.txt
python idf_analysis.py
```
Plots are saved in `plots/`. The script starts from the annual maximum
series; screening of the raw hourly data is not included.

![100-year IDF comparison](plots/IDF_100yr_comparison.png)

## Limitations
- Telemetry stations have only 2 years of data, so their curves are indicative
- 100 and 150 year values are extrapolations well beyond the record
- No durations shorter than 1 hour

## Author
Ismayil Hussain, M.Tech Hydraulics Engineering
