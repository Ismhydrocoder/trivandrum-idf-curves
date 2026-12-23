"""
Rainfall frequency analysis and IDF curves - Thiruvananthapuram rain gauge stations.
Input : annual maximum series (AMS, mm) for durations 1,2,3,6,12,24 h
Output: design depths, intensities, IDF equation constants, and IDF plots
Run   : python idf_analysis.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

DUR = np.array([1, 2, 3, 6, 12, 24])                # durations (h)
RP_FIT = np.array([2, 5, 10, 25, 50, 100, 150])      # return periods used for the fit (years)
RP_OUT = [25, 50, 100, 150]                          # return periods reported

# ---------------- 1. Annual maximum series (mm) ----------------
AMS = {
    "Vamanapuram": {
        2001: [45, 47, 47, 52, 79, 105.8], 2003: [23, 23, 23, 32, 43, 43],
        2004: [25, 40, 40, 61, 72, 105.5], 2005: [68.5, 95.5, 105.5, 112.5, 121.5, 147],
        2006: [31.5, 39.5, 54, 60, 63, 67], 2007: [38, 45, 45, 66.5, 69.5, 95],
        2008: [29, 54, 64, 75, 91.5, 106.5], 2009: [25, 34, 34, 50, 67, 75],
        2011: [50, 90, 110, 195, 255, 255], 2013: [27, 35, 52, 55, 58, 64]},
    "Aruvikkara": {2021: [64, 66, 79.5, 88.5, 103.5, 114.5], 2022: [26, 36, 36, 38, 52, 65]},
    "Aryanad": {2021: [40.5, 52, 81, 88, 93, 95.5], 2022: [38.5, 58, 58.5, 80, 91, 139.5]},
    "Maruthankuzhy": {2021: [22, 37, 54, 58, 61.5, 78.5], 2022: [31.5, 43, 45.5, 48, 57, 63.5]},
    "Nedumangad": {2021: [58.5, 71.5, 79, 89, 103, 136.5], 2022: [47, 51, 54, 54.5, 63, 82]},
    "Perumkadavila": {2021: [33.5, 45, 56.5, 63.5, 94, 124],
                      2022: [30.5, 46, 50, 56.5, 61.5, 90]},
}
os.makedirs("plots", exist_ok=True)
LONG = "Vamanapuram"                                   # only station with a usable record
ams = {s: np.array(list(v.values()), float) for s, v in AMS.items()}   # rows = years

# ---------------- 2. Gumbel (EV-1) frequency factor ----------------
def kt(T):
    """Gumbel frequency factor K_T"""
    T = np.asarray(T, float)
    return -(np.sqrt(6) / np.pi) * (0.5772 + np.log(np.log(T / (T - 1))))

# ---------------- 3. Regional growth factor (index-flood) ----------------
pooled = np.vstack([ams[s] / ams[s].mean(axis=0) for s in ams])      # dimensionless maxima
cv_reg = pooled.std(axis=0, ddof=1) / pooled.mean(axis=0)
print("Pooled station-years:", pooled.shape[0])
print("Regional Cv (1,2,3,6,12,24 h):", np.round(cv_reg, 2))

def depth(station, T):
    """Design rainfall depth (mm) for return period T for all durations"""
    x = ams[station]
    if station == LONG:                                    # at-site Gumbel
        return x.mean(axis=0) + kt(T) * x.std(axis=0, ddof=1)
    return x.mean(axis=0) * (1 + kt(T) * cv_reg)           # regional Gumbel (index-flood)

# ---------------- 4. IDF equation   i = K T^a / (t + b)^n ----------------
def idf(X, K, a, b, n):
    T, t = X
    return K * T**a / (t + b) ** n

rows, tables = [], {}
Tg, tg = np.meshgrid(RP_FIT, DUR, indexing="ij")
for s in ams:
    D = np.array([depth(s, T) for T in RP_FIT])            # depth [T x t]
    I = D / DUR                                            # intensity (mm/h)
    p, _ = curve_fit(idf, (Tg.ravel(), tg.ravel()), I.ravel(),
                     p0=[50, 0.2, 1, 0.75], bounds=([1, 0, 0, 0.2], [500, 0.5, 10, 2]))
    pred = idf((Tg.ravel(), tg.ravel()), *p)
    r2 = 1 - ((I.ravel() - pred) ** 2).sum() / ((I.ravel() - I.mean()) ** 2).sum()
    rows.append([s, *np.round(p, 3), round(r2, 3)])
    out = [T for T in RP_OUT]
    tables[s] = (pd.DataFrame([depth(s, T) for T in out], index=[f"{T} years" for T in out],

                              columns=[f"{d} h" for d in DUR]).round(1),
                 pd.DataFrame([depth(s, T) / DUR for T in out], index=[f"{T} years" for T in out],
                              columns=[f"{d} h" for d in DUR]).round(1), p)

stations = [s for s in ams]
print(pd.DataFrame(rows, columns=["Station", "K", "a", "b", "n", "R2"]).to_string(index=False))
for s in stations:
    print(f"\n{s}: rainfall depth (mm)\n{tables[s][0]}")
    print(f"{s}: rainfall intensity (mm/h)\n{tables[s][1]}")

# ---------------- 5. Plots ----------------
tt = np.linspace(1, 24, 200)
for s in stations:
    p = tables[s][2]
    plt.figure(figsize=(6, 4.3))
    for T in RP_OUT:
        plt.plot(tt, idf((T, tt), *p), label=f"{T}-year")
        plt.plot(DUR, depth(s, T) / DUR, "o", ms=3, color="k")
    plt.xscale("log"); plt.yscale("log")
    plt.xlabel("Duration (h)"); plt.ylabel("Intensity (mm/h)")
    plt.title(f"IDF curves - {s}"); plt.legend(); plt.grid(True, which="both", alpha=.3)
    plt.tight_layout(); plt.savefig(f"plots/IDF_{s}.png", dpi=200); plt.close()

# 100-year IDF comparison of all stations (Figure 4.9)
plt.figure(figsize=(6, 4.3))
for s in stations:
    plt.plot(tt, idf((100, tt), *tables[s][2]), label=s)
plt.xscale("log"); plt.yscale("log")
plt.xlabel("Duration (h)"); plt.ylabel("Intensity (mm/h)")
plt.title("100-year IDF: station comparison"); plt.legend(); plt.grid(True, which="both", alpha=.3)
plt.tight_layout(); plt.savefig("plots/IDF_100yr_comparison.png", dpi=200); plt.close()

# 24-h rainfall depth against return period (Figure 4.10)
Ts = np.array([2, 5, 10, 25, 50, 100, 150])
plt.figure(figsize=(6, 4.3))
for s in stations:
    plt.plot(Ts, [depth(s, T)[-1] for T in Ts], marker="o", ms=3, label=s)
plt.xscale("log"); plt.xticks(Ts, [str(t) for t in Ts])
plt.xlabel("Return period (years)"); plt.ylabel("24-h rainfall depth (mm)")
plt.legend(); plt.grid(True, alpha=.3); plt.tight_layout()
plt.savefig("plots/Depth24h_vs_RP.png", dpi=200); plt.close()

# Gumbel probability plot with Weibull plotting positions - Vamanapuram (Figure 4.1)
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a, j, name in zip(ax, [0, 5], ["1-hour", "24-hour"]):
    x = np.sort(ams[LONG][:, j])                       # ascending
    n = len(x); m = np.arange(n, 0, -1)                # rank 1 = largest
    T_w = (n + 1) / m                                  # Weibull: T = (n+1)/m
    a.plot(T_w, x, "o", label="Observed (Weibull)")
    Tl = np.linspace(1.2, 150, 300)
    a.plot(Tl, ams[LONG][:, j].mean() + kt(Tl) * ams[LONG][:, j].std(ddof=1), label="Gumbel fit")
    a.set_xscale("log"); a.set_xlabel("Return period (years)")
    a.set_ylabel("Rainfall depth (mm)"); a.set_title(f"{name} duration"); a.legend()
    a.grid(True, which="both", alpha=.3)
plt.tight_layout(); plt.savefig("plots/Gumbel_plot_Vamanapuram.png", dpi=200); plt.close()
