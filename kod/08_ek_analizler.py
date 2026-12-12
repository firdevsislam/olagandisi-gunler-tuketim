"""08 - Ek analizler: kış plasebosu, duyarlılık ve hata ayrıştırması.

Kullanım: python 08_ek_analizler.py <veri.csv> <cikti_klasoru>
1. Kış haftalarıyla (aralık-şubat) sınırlı plasebo, Yöntem A.
2. Plasebo ters çevirme aralığı: gözlenen sapma - plasebo yüzdelikleri (etkinin uyumlu olduğu aralık).
3. Duyarlılık: ağaç sayısı (300/1200), yaprak sayısı (31/127), B ön dönemi (21/28 gün), Δ referansı (3/6 hafta).
4. F1'in normal günlerdeki en büyük mutlak hatalı 100 saati (03_tahmin.py çıktısından).
5. Haziran 2024 modelinin eğitim verisindeki bayramlar.
Temel ayarlar 02_karsi_olgusal.py ile aynıdır; temel satır 02'nin sonuçlarını yeniden üretmelidir (kontrol edilir).
"""
import sys, os, json
import numpy as np
import pandas as pd
import lightgbm as lgb
sys.path.insert(0, os.path.dirname(__file__))
from takvim import gun_tablosu, BAYRAM_PENCERE, DEPREM_PENCERE

VERI = sys.argv[1] if len(sys.argv) > 1 else "tuketim_2023_2024_saatlik.csv"
CIKTI = sys.argv[2] if len(sys.argv) > 2 else "cikti"
SEED = 42
TEMEL_PARAM = dict(n_estimators=600, learning_rate=0.03, num_leaves=63, min_child_samples=20,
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
X_COL = ["saat", "hg", "s1", "c1", "s2", "c2", "s3", "c3", "trend"]
nm = d.normal == 1
kat = (d.trend // 28) % 5
S_DEP = pd.Timestamp(DEPREM_PENCERE[0])


def p_deger(plasebo, sapma):
    """(r + 1) / (n + 1); r: mutlak değerce olay sapmasına eşit veya büyük plasebo sayısı."""
    return float(((np.abs(plasebo) >= abs(sapma)).sum() + 1) / (len(plasebo) + 1))


def yontem_A(param):
    pred = pd.Series(np.nan, index=d.index)
    for f in range(5):
        tr, te = nm & (kat != f), nm & (kat == f)
        m = lgb.LGBMRegressor(**param).fit(d.loc[tr, X_COL], d.loc[tr, "Tuketim"])
        pred[te] = m.predict(d.loc[te, X_COL])
    m = lgb.LGBMRegressor(**param).fit(d.loc[nm, X_COL], d.loc[nm, "Tuketim"])
    pred[~nm] = m.predict(d.loc[~nm, X_COL])
    G = d.assign(A=pred).groupby("gun").agg(gercek=("Tuketim", "sum"), A=("A", "sum")).join(gun)
    G["hg"] = G.index.dayofweek
    return G


def hafta(G, pzt, col="A"):
    w = G.loc[pzt: pzt + pd.Timedelta(days=4)]
    return float(w.gercek.sum() / w[col].sum() - 1), bool((w.normal == 1).all() and len(w) == 5)


def plasebo_A(G, aylar=None):
    out = []
    for p in G.index[G.hg == 0]:
        if aylar and p.month not in aylar:
            continue
        s, ok = hafta(G, p)
        if ok:
            out.append(s)
    return np.array(out)


def sonuc_A(G):
    a, b = (pd.Timestamp(x) for x in BAYRAM_PENCERE["Ramazan 2024"])
    w = G.loc[a:b]
    r = w[w.bayram_gun_no > 0]
    ram = float(r.gercek.sum() / r.A.sum() - 1)
    dep, _ = hafta(G, S_DEP)
    pl = plasebo_A(G)
    return dict(ramazan2024_A=round(ram * 100, 2), deprem1_A=round(dep * 100, 2),
                plaseboA_p2_5=round(float(np.quantile(pl, .025)) * 100, 2),
                plaseboA_p97_5=round(float(np.quantile(pl, .975)) * 100, 2),
                deprem1_A_aralik_icinde=bool(np.quantile(pl, .025) <= dep <= np.quantile(pl, .975)),
                deprem1_A_p=round(p_deger(pl, dep), 3), plaseboA_n=int(len(pl)))


GD = d.groupby("gun").agg(gercek=("Tuketim", "sum")).join(gun)
GD["hg"] = GD.index.dayofweek


def taban_B(S, hedef, on_gun):
    on = d.loc[S - pd.Timedelta(days=on_gun): S - pd.Timedelta(hours=1)]
    prof = on.groupby(["hg", "saat"]).Tuketim.mean()
    return pd.Series({g: float(prof.loc[g.dayofweek].sum()) for g in hedef})


def sonuc_B(on_gun, k=0, aylar=None):
    """Deprem k+1. hafta Yöntem B sapması ve plasebosu (ön dönem uzunluğu on_gun)."""
    p = S_DEP + pd.Timedelta(days=7 * k)
    w = GD.loc[p: p + pd.Timedelta(days=4)]
    dep = float(w.gercek.sum() / taban_B(S_DEP, w.index, on_gun).sum() - 1)
    pl = []
    for S in GD.index[GD.hg == 0]:
        if aylar and S.month not in aylar:
            continue
        on = GD.loc[S - pd.Timedelta(days=on_gun): S - pd.Timedelta(days=1)]
        if len(on) < on_gun or not (on.normal == 1).all():
            continue
        q = S + pd.Timedelta(days=7 * k)
        ww = GD.loc[q: q + pd.Timedelta(days=4)]
        if len(ww) < 5 or not (ww.normal == 1).all():
            continue
        pl.append(float(ww.gercek.sum() / taban_B(S, ww.index, on_gun).sum() - 1))
    pl = np.array(pl)
    return dep, pl


H = d.Tuketim.values.reshape(-1, 24)
nor = GD.normal.values
i6 = GD.index.get_loc(pd.Timestamp("2023-02-06"))


def delta(i, n_ref):
    ref = H[[i - 7 * k for k in range(1, n_ref + 1)]].mean(axis=0)
    s = H[i] / ref - 1
    return float(s[5:24].mean() - s[0:4].mean())


def sonuc_delta(n_ref):
    pl = np.array([delta(i, n_ref) for i in range(7 * n_ref, len(GD))
                   if nor[i] and all(nor[i - 7 * k] for k in range(1, n_ref + 1))])
    d6 = delta(i6, n_ref)
    return dict(delta=round(d6 * 100, 2), plasebo_n=int(len(pl)), plasebo_min=round(float(pl.min()) * 100, 2),
                tum_plasebolardan_kucuk=bool(d6 < pl.min()),
                p_tek_yon=round(float(((pl <= d6).sum() + 1) / (len(pl) + 1)), 4))


R = {}
# ---- Temel ve duyarlılık, Yöntem A ----
G0 = yontem_A(TEMEL_PARAM)
duy = {"temel": sonuc_A(G0)}
for ad, deg in (("agac_300", dict(n_estimators=300)), ("agac_1200", dict(n_estimators=1200)),
                ("yaprak_31", dict(num_leaves=31)), ("yaprak_127", dict(num_leaves=127))):
    duy[ad] = sonuc_A(yontem_A({**TEMEL_PARAM, **deg}))
for on_gun in (14, 21, 28):
    dep, pl = sonuc_B(on_gun)
    duy[f"B_on_{on_gun}"] = dict(deprem1_B=round(dep * 100, 2), plaseboB_n=int(len(pl)),
                                 plaseboB_p2_5=round(float(np.quantile(pl, .025)) * 100, 2),
                                 plaseboB_p97_5=round(float(np.quantile(pl, .975)) * 100, 2),
                                 deprem1_B_aralik_icinde=bool(np.quantile(pl, .025) <= dep <= np.quantile(pl, .975)),
                                 deprem1_B_p=round(p_deger(pl, dep), 3))
for n_ref in (3, 4, 6):
    duy[f"delta_ref_{n_ref}"] = sonuc_delta(n_ref)
R["duyarlilik"] = duy

# 02 ile tutarlılık kontrolü
K = json.load(open(os.path.join(CIKTI, "sonuclar_karsi_olgusal.json"), encoding="utf-8"))
assert duy["temel"]["ramazan2024_A"] == K["bayram"]["Ramazan 2024"]["resmi_gun_sapma_A_ort"]
assert duy["temel"]["deprem1_A"] == K["deprem"]["haftalar"][0]["sapma_A"]
assert duy["B_on_14"]["deprem1_B"] == K["deprem"]["haftalar"][0]["sapma_B"]
assert duy["delta_ref_4"]["delta"] == K["deprem"]["gun_ici_kirilma"]["delta_6subat"]
R["temel_02_ile_ayni"] = True

# ---- Kış plasebosu (aralık-şubat), Yöntem A ----
plK = plasebo_A(G0, aylar={12, 1, 2})
s1 = K["deprem"]["haftalar"][0]["sapma_A"] / 100
R["kis_plasebo_A"] = dict(n=int(len(plK)), p2_5=round(float(np.quantile(plK, .025)) * 100, 2),
                         p97_5=round(float(np.quantile(plK, .975)) * 100, 2),
                         ilk_hafta_aralik_icinde=bool(np.quantile(plK, .025) <= s1 <= np.quantile(plK, .975)),
                         ilk_hafta_p=round(p_deger(plK, s1), 3),
                         pazartesiler=[str(p.date()) for p in G0.index[G0.hg == 0]
                                       if p.month in (12, 1, 2) and hafta(G0, p)[1]])

R["kis_plasebo_A"]["haftalar"] = []
for h in K["deprem"]["haftalar"]:
    s = h["sapma_A"] / 100
    R["kis_plasebo_A"]["haftalar"].append(dict(hafta=h["hafta"], sapma_A=h["sapma_A"],
        aralik_icinde=bool(np.quantile(plK, .025) <= s <= np.quantile(plK, .975)), p=round(p_deger(plK, s), 3)))
# ---- Mevsimlere göre plasebo dağılımı ve genişletilmiş kış tanımları ----
PLA = pd.Series({p: hafta(G0, p)[0] for p in G0.index[G0.hg == 0] if hafta(G0, p)[1]}).sort_index()
MEVSIM = {"Kış (aralık–şubat)": [12, 1, 2], "İlkbahar": [3, 4, 5], "Yaz": [6, 7, 8], "Sonbahar": [9, 10, 11]}
R["mevsim_plasebo_A"] = {ad: dict(n=int(PLA.index.month.isin(ay).sum()),
                                  std=round(float(PLA[PLA.index.month.isin(ay)].std()) * 100, 2),
                                  en_dusuk=round(float(PLA[PLA.index.month.isin(ay)].min()) * 100, 2),
                                  en_yuksek=round(float(PLA[PLA.index.month.isin(ay)].max()) * 100, 2))
                         for ad, ay in MEVSIM.items()}
R["genis_kis_plasebo_A"] = {}
for ad, ay in (("kasim_mart", [11, 12, 1, 2, 3]), ("ekim_mart", [10, 11, 12, 1, 2, 3])):
    x = PLA[PLA.index.month.isin(ay)].values
    R["genis_kis_plasebo_A"][ad] = dict(n=int(len(x)), p_haftalar=[round(p_deger(x, h["sapma_A"] / 100), 3)
                                                                    for h in K["deprem"]["haftalar"]])
_ardisik = PLA.index.to_series().diff().dt.days.values == 7
R["plasebo_gecikme1_korelasyon"] = dict(
    tum_plasebo_haftalari=round(float(np.corrcoef(PLA.values[:-1][_ardisik[1:]], PLA.values[1:][_ardisik[1:]])[0, 1]), 2),
    ardisik_cift_sayisi=int(_ardisik[1:].sum()))
_kis = PLA[PLA.index.month.isin([12, 1, 2])]
_kis_donem = [f"{t.year if t.month == 12 else t.year - 1}-{t.year + 1 if t.month == 12 else t.year}" for t in _kis.index]
R["kis_plasebo_kis_donemleri"] = {k: _kis_donem.count(k) for k in sorted(set(_kis_donem))}

R["kis_plasebo_B"] = []
for k in range(4):
    depk, plBK = sonuc_B(14, k, aylar={12, 1, 2})
    R["kis_plasebo_B"].append(dict(hafta=k + 1, sapma_B=round(depk * 100, 2), n=int(len(plBK)),
        p2_5=round(float(np.quantile(plBK, .025)) * 100, 2), p97_5=round(float(np.quantile(plBK, .975)) * 100, 2),
        aralik_icinde=bool(np.quantile(plBK, .025) <= depk <= np.quantile(plBK, .975)), p=round(p_deger(plBK, depk), 3)))

# ---- Plasebo ters çevirme aralığı (ilk hafta) ----
plA = plasebo_A(G0)
dep_B, plB = sonuc_B(14)
R["ters_cevirme_ilk_hafta"] = {
    "A": [round((s1 - float(np.quantile(plA, .975))) * 100, 2), round((s1 - float(np.quantile(plA, .025))) * 100, 2)],
    "B": [round((dep_B - float(np.quantile(plB, .975))) * 100, 2), round((dep_B - float(np.quantile(plB, .025))) * 100, 2)],
    "aciklama": "etki = gözlenen sapma - normal dalgalanma; %95 plasebo aralığı ters çevrilerek bulunan, verinin uyumlu olduğu etki aralığı (yüzde)"}

# ---- 6 Şubat: 05.00-24.00 ortalama sapması (gün içi kırılmanın sabah terimi) ----
ref4 = H[[i6 - 7 * k for k in range(1, 5)]].mean(axis=0)
s6 = H[i6] / ref4 - 1
R["6subat_saat5_23_ort"] = round(float(s6[5:24].mean()) * 100, 2)

# ---- F1'in normal günlerdeki en büyük 100 hatası ----
T = pd.read_csv(os.path.join(CIKTI, "tahmin_2024.csv"), parse_dates=["Zaman"]).set_index("Zaman")
nT = T[T.grup == "normal"].copy()
nT["ae1"] = (nT.Tuketim - nT.F1).abs()
nT["ae0"] = (nT.Tuketim - nT.F0).abs()
top = nT.nlargest(100, "ae1")
gunler = top.index.normalize().value_counts()
R["F1_en_buyuk_100"] = dict(
    ay_dagilimi={str(k): int(v) for k, v in top.index.month.value_counts().sort_index().items()},
    gun_sayisi=int(len(gunler)),
    en_cok_gun=[[str(k.date()), int(v)] for k, v in gunler.head(12).items()],
    haftanin_gunu={str(k): int(v) for k, v in top.index.dayofweek.value_counts().sort_index().items()},
    hata_karesi_payi_yuzde=round(float((top.ae1 ** 2).sum() / (nT.ae1 ** 2).sum() * 100), 1),
    F0_ayni_saatlerde_ort_mutlak_hata=round(float(top.ae0.mean()), 0),
    F1_ayni_saatlerde_ort_mutlak_hata=round(float(top.ae1.mean()), 0),
    F1_RMSE_ilk100_haric=round(float(np.sqrt((nT.drop(top.index).ae1 ** 2).mean())), 0),
    F0_RMSE_ilk100_haric=round(float(np.sqrt((nT.drop(top.index).ae0 ** 2).mean())), 0))
top[["Tuketim", "F0", "F1", "ae1"]].to_csv(os.path.join(CIKTI, "F1_normal_en_buyuk_100.csv"))

# ---- Haziran 2024 modelinin eğitim verisindeki bayramlar ----
egitim_bitis = pd.Timestamp("2024-06-01")
R["haziran2024_egitimdeki_bayramlar"] = [ad for ad, (a, b) in BAYRAM_PENCERE.items() if pd.Timestamp(b) < egitim_bitis]

with open(os.path.join(CIKTI, "sonuclar_ek.json"), "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1)
print(json.dumps(R, ensure_ascii=False, indent=1))
