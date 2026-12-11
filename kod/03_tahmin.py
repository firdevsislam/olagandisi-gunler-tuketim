"""03 - Özel günlerin gün öncesi (day-ahead) tahmin hatasına etkisi, 2024 test yılı.

Kullanım: python 03_tahmin.py <veri.csv> <cikti_klasoru>
Kurulum: 2024'ün her ayı için model, o aydan önceki tüm verilerle yeniden eğitilir (genişleyen pencere).
Deprem penceresi (6 Şub-5 Mar 2023) eğitimden çıkarılır. Gecikmeler >= 48 saat (gün öncesi kısıtı).
F0: haftalık naif (t-168), F1: LightGBM takvim+gecikme, F2: F1 + özel gün özellikleri.
"""
import sys, os, json
import numpy as np
import pandas as pd
import lightgbm as lgb
sys.path.insert(0, os.path.dirname(__file__))
from takvim import gun_tablosu, BAYRAM_PENCERE

VERI = sys.argv[1] if len(sys.argv) > 1 else "tuketim_2023_2024_saatlik.csv"
CIKTI = sys.argv[2] if len(sys.argv) > 2 else "cikti"
SEED = 42
PARAM = dict(n_estimators=600, learning_rate=0.03, num_leaves=63, min_child_samples=20,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.9, random_state=SEED,
             deterministic=True, force_row_wise=True, n_jobs=4, verbose=-1)

df = pd.read_csv(VERI, parse_dates=["Zaman"]).set_index("Zaman").sort_index()
gun = gun_tablosu(df.index)
d = df.copy()
d["gun"] = d.index.normalize()
d = d.join(gun, on="gun")
d["saat"] = d.index.hour
d["hg"] = d.index.dayofweek
doy = d.index.dayofyear.values
for k in (1, 2, 3):
    d[f"s{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
    d[f"c{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
d["trend"] = (d["gun"] - d["gun"].min()).dt.days
y = d.Tuketim
for L in (48, 72, 168, 336):
    d[f"lag{L}"] = y.shift(L)
d["ort168_48"] = y.shift(48).rolling(168).mean()
for L in (48, 168, 336):
    d[f"ozel_lag{L}"] = d.ozel.shift(L)
TEMEL = ["saat", "hg", "s1", "c1", "s2", "c2", "s3", "c3", "trend",
         "lag48", "lag72", "lag168", "lag336", "ort168_48"]
OZEL = ["resmi", "arife", "idari", "bayram_pencere", "bayram_gun_no",
        "ozel_lag48", "ozel_lag168", "ozel_lag336"]

test = d.loc["2024"].copy()
test["F0"] = test.lag168
for ad, cols in (("F1", TEMEL), ("F2", TEMEL + OZEL)):
    test[ad] = np.nan
    for ay in range(1, 13):
        bas = pd.Timestamp(f"2024-{ay:02d}-01")
        tr = d.loc[:bas - pd.Timedelta(hours=1)].dropna(subset=cols)
        tr = tr[tr.deprem == 0]
        m = lgb.LGBMRegressor(**PARAM).fit(tr[cols], tr.Tuketim)
        idx = test.index[test.index.month == ay]
        test.loc[idx, ad] = m.predict(test.loc[idx, cols])
assert test[["F0", "F1", "F2"]].notna().all().all()

def mape(a, p):
    return float(np.mean(np.abs(a - p) / a) * 100)

def rmse(a, p):
    return float(np.sqrt(np.mean((a - p) ** 2)))

# Gün grupları
test["grup"] = "normal"
etkilenen = (test.ozel == 0) & ((test.ozel_lag168 == 1) | (test.ozel_lag336 == 1) | (test.ozel_lag48 == 1))
test.loc[etkilenen, "grup"] = "ozel_sonrasi"
test.loc[test.ozel == 1, "grup"] = "ozel"
R = {"n_saat": int(len(test)), "gruplar_saat": test.grup.value_counts().to_dict(),
     "gruplar_gun": (test.grup.value_counts() // 24).to_dict()}
tab = []
for g in ["tum", "normal", "ozel", "ozel_sonrasi"]:
    t = test if g == "tum" else test[test.grup == g]
    tab.append({"grup": g, "n_saat": int(len(t)),
                **{f"MAPE_{m}": round(mape(t.Tuketim, t[m]), 2) for m in ("F0", "F1", "F2")},
                **{f"RMSE_{m}": round(rmse(t.Tuketim, t[m]), 0) for m in ("F0", "F1", "F2")}})
R["tablo"] = tab
for ad, (a, b) in BAYRAM_PENCERE.items():
    if not a.startswith("2024"):
        continue
    t = test.loc[a:b]
    R[ad] = {m: round(mape(t.Tuketim, t[m]), 2) for m in ("F0", "F1", "F2")}
    # bayram sonrası 14 gün
    t2 = test.loc[pd.Timestamp(b) + pd.Timedelta(days=1): pd.Timestamp(b) + pd.Timedelta(days=14)]
    R[ad + " sonrasi 14 gun"] = {m: round(mape(t2.Tuketim, t2[m]), 2) for m in ("F0", "F1", "F2")}

# Kurban 2024 penceresinde F2'nin günlük MAPE'si (hatanın hangi günlerde yoğunlaştığı)
kw = test.loc["2024-06-15":"2024-06-23"]
R["Kurban 2024 F2 gunluk MAPE"] = {str(k): round(float(v), 2) for k, v in
    (np.abs(kw.Tuketim - kw.F2) / kw.Tuketim * 100).groupby(kw.index.date).mean().items()}
R["Kurban 2024 F1 gunluk MAPE"] = {str(k): round(float(v), 2) for k, v in
    (np.abs(kw.Tuketim - kw.F1) / kw.Tuketim * 100).groupby(kw.index.date).mean().items()}

# Diebold-Mariano (günlük ortalama mutlak yüzde hata farkı, Newey-West, gecikme 7)
def dm(e1, e2, h=7):
    dd = e1 - e2
    n = len(dd)
    mu = dd.mean()
    g0 = np.mean((dd - mu) ** 2)
    s = g0 + 2 * sum((1 - k / (h + 1)) * np.mean((dd[k:] - mu) * (dd[:-k] - mu)) for k in range(1, h + 1))
    stat = mu / np.sqrt(s / n)
    from scipy.stats import norm
    return float(stat), float(2 * (1 - norm.cdf(abs(stat))))

ape = test.assign(**{f"e{m}": np.abs(test.Tuketim - test[m]) / test.Tuketim * 100 for m in ("F0", "F1", "F2")})
gd = ape.groupby("gun")[["eF0", "eF1", "eF2"]].mean()
R["DM_F1_vs_F2_tum"] = [round(v, 4) for v in dm(gd.eF1.values, gd.eF2.values)]
R["DM_F0_vs_F2_tum"] = [round(v, 4) for v in dm(gd.eF0.values, gd.eF2.values)]
gn = ape[ape.grup == "normal"].groupby("gun")[["eF1", "eF2"]].mean()
R["DM_F1_vs_F2_normal"] = [round(v, 4) for v in dm(gn.eF1.values, gn.eF2.values)]
# Özel günlerde hatanın toplam hataya katkısı
for m in ("F1", "F2"):
    ae = np.abs(test.Tuketim - test[m])
    R[f"{m}_ozel+sonrasi_mutlak_hata_payi_%"] = round(float(ae[test.grup != "normal"].sum() / ae.sum() * 100), 1)
# F1 -> F2 toplam mutlak hata azalmasının gruplara dağılımı
azal = (np.abs(test.Tuketim - test.F1) - np.abs(test.Tuketim - test.F2)).groupby(test.grup).sum()
R["F1_F2_iyilesme_payi_%"] = {k: round(float(v / azal.sum() * 100), 1) for k, v in azal.items()}
R["ozel+sonrasi_saat_payi_%"] =round(float((test.grup != "normal").mean() * 100), 1)

test[["Tuketim", "F0", "F1", "F2", "grup"]].to_csv(os.path.join(CIKTI, "tahmin_2024.csv"))
with open(os.path.join(CIKTI, "sonuclar_tahmin.json"), "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1)
print(json.dumps(R, ensure_ascii=False, indent=1))
