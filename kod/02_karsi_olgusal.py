"""02 - Karşı-olgusal (olay olmasaydı) tüketim tahmini, deprem ve bayram etkileri, plasebo testi.

Kullanım: python 02_karsi_olgusal.py <veri.csv> <cikti_klasoru>
Yöntem A: Yalnızca normal günlerle eğitilen takvim tabanlı LightGBM (gecikme yok).
          Normal günlerin tahmini 28 günlük bloklar üzerinden çapraz-uydurma (5 kat) ile örneklem dışıdır.
Yöntem B: Olaydan önceki 14 günün aynı haftagünü-saat ortalaması (yerel taban çizgisi).
Plasebo: Aynı ölçüt, olay içermeyen tüm uygun haftalara uygulanır; olayın sapması bu dağılımla karşılaştırılır.
"""
import sys, os, json
import numpy as np
import pandas as pd
import lightgbm as lgb
sys.path.insert(0, os.path.dirname(__file__))
from takvim import gun_tablosu, BAYRAM_PENCERE, DEPREM_PENCERE, RESMI_TATIL

VERI = sys.argv[1] if len(sys.argv) > 1 else "tuketim_2023_2024_saatlik.csv"
CIKTI = sys.argv[2] if len(sys.argv) > 2 else "cikti"
os.makedirs(CIKTI, exist_ok=True)
SEED = 42
PARAM = dict(n_estimators=600, learning_rate=0.03, num_leaves=63, min_child_samples=20,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.9, random_state=SEED,
             deterministic=True, force_row_wise=True, n_jobs=4, verbose=-1)

df = pd.read_csv(VERI, parse_dates=["Zaman"]).set_index("Zaman").sort_index()
assert len(df) == 17544 and df.index.is_unique and df.Tuketim.notna().all() and (df.Tuketim > 0).all()
y = df.Tuketim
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

# ---------- Yöntem A ----------
nm = d.normal == 1
blok = (d.trend // 28)
kat = blok % 5
d["pred_A"] = np.nan
for f in range(5):
    tr = nm & (kat != f)
    te = nm & (kat == f)
    m = lgb.LGBMRegressor(**PARAM).fit(d.loc[tr, X_COL], d.loc[tr, "Tuketim"])
    d.loc[te, "pred_A"] = m.predict(d.loc[te, X_COL])
m_all = lgb.LGBMRegressor(**PARAM).fit(d.loc[nm, X_COL], d.loc[nm, "Tuketim"])
d.loc[~nm, "pred_A"] = m_all.predict(d.loc[~nm, X_COL])
assert d.pred_A.notna().all()

def mape(a, p):
    return float(np.mean(np.abs(a - p) / a) * 100)

G = d.groupby("gun").agg(gercek=("Tuketim", "sum"), A=("pred_A", "sum")).join(gun)
G["hg"] = G.index.dayofweek
G["sapma_A"] = G.gercek / G.A - 1
R = {}
R["veri"] = dict(n_saat=int(len(df)), baslangic=str(df.index.min()), bitis=str(df.index.max()),
                 eksik=0, sifir=0, ort_MWh=round(float(y.mean()), 1),
                 min_MWh=round(float(y.min()), 1), min_zaman=str(y.idxmin()),
                 maks_MWh=round(float(y.max()), 1), maks_zaman=str(y.idxmax()),
                 yil_toplam_TWh={str(k): round(float(v) / 1e6, 2) for k, v in y.groupby(y.index.year).sum().items()},
                 n_normal_gun=int(gun.normal.sum()), n_ozel_gun=int(gun.ozel.sum()), n_deprem_gun=int(gun.deprem.sum()))
nd = G[G.normal == 1]
R["model_A_uyum"] = dict(
    saatlik_MAPE=round(mape(d.loc[nm, "Tuketim"], d.loc[nm, "pred_A"]), 2),
    gunluk_MAPE=round(mape(nd.gercek, nd.A), 2),
    gunluk_sapma_p2_5=round(float(nd[nd.hg < 5].sapma_A.quantile(0.025)) * 100, 2),
    gunluk_sapma_p97_5=round(float(nd[nd.hg < 5].sapma_A.quantile(0.975)) * 100, 2),
    gunluk_sapma_std=round(float(nd[nd.hg < 5].sapma_A.std()) * 100, 2))

# Plasebo A: tamamı normal olan hafta içi blokları (Pzt-Cum)
def hafta_sapma(Gs, pzt, col):
    w = Gs.loc[pzt: pzt + pd.Timedelta(days=4)]
    return float(w.gercek.sum() / w[col].sum() - 1), bool((w.normal == 1).all() and len(w) == 5)

pzts = G.index[G.hg == 0]
plA = [s for p in pzts for s, ok in [hafta_sapma(G, p, "A")] if ok]
plA = np.array(plA)

# ---------- Yöntem B (yerel taban çizgisi) ----------
def taban_B(S, hedef_gunler):
    """S öncesi 14 günün aynı haftagünü-saat ortalaması; hedef günlerin günlük toplam tahmini."""
    on = d.loc[S - pd.Timedelta(days=14): S - pd.Timedelta(hours=1)]
    prof = on.groupby(["hg", "saat"]).Tuketim.mean()
    out = {}
    for g in hedef_gunler:
        out[g] = float(prof.loc[g.dayofweek].sum())
    return pd.Series(out)

def plasebo_B(k):
    vals = []
    for S in pzts:
        on = G.loc[S - pd.Timedelta(days=14): S - pd.Timedelta(days=1)]
        if len(on) < 14 or not (on.normal == 1).all():
            continue
        p = S + pd.Timedelta(days=7 * k)
        w = G.loc[p: p + pd.Timedelta(days=4)]
        if len(w) < 5 or not (w.normal == 1).all():
            continue
        b = taban_B(S, w.index)
        vals.append(float(w.gercek.sum() / b.sum() - 1))
    return np.array(vals)

def p_deger(plasebo, sapma):
    """Phipson ve Smyth (2010): p = (r + 1) / (n + 1); r, mutlak değerce olay sapmasına eşit veya büyük plasebo sayısı."""
    return float(((np.abs(plasebo) >= abs(sapma)).sum() + 1) / (len(plasebo) + 1))

# ---------- Deprem ----------
S = pd.Timestamp(DEPREM_PENCERE[0])
dep_gun = G.loc[DEPREM_PENCERE[0]:DEPREM_PENCERE[1]].copy()
dep_gun["B"] = taban_B(S, dep_gun.index)
dep_gun["sapma_B"] = dep_gun.gercek / dep_gun.B - 1
deprem = {"haftalar": []}
for k in range(4):
    p = S + pd.Timedelta(days=7 * k)
    w = dep_gun.loc[p: p + pd.Timedelta(days=4)]
    sA = float(w.gercek.sum() / w.A.sum() - 1)
    sB = float(w.gercek.sum() / w.B.sum() - 1)
    plB = plasebo_B(k)
    deprem["haftalar"].append(dict(
        hafta=k + 1, bas=str(p.date()), bit=str((p + pd.Timedelta(days=4)).date()),
        sapma_A=round(sA * 100, 2), sapma_B=round(sB * 100, 2),
        plaseboA_n=int(len(plA)), plaseboA_p2_5=round(float(np.quantile(plA, .025)) * 100, 2),
        plaseboA_p97_5=round(float(np.quantile(plA, .975)) * 100, 2),
        plaseboA_p_deger=round(p_deger(plA, sA), 3),
        plaseboB_n=int(len(plB)), plaseboB_p2_5=round(float(np.quantile(plB, .025)) * 100, 2),
        plaseboB_p97_5=round(float(np.quantile(plB, .975)) * 100, 2),
        plaseboB_p_deger=round(p_deger(plB, sB), 3),
        gercek_GWh=round(float(w.gercek.sum()) / 1e3, 1), A_GWh=round(float(w.A.sum()) / 1e3, 1),
        B_GWh=round(float(w.B.sum()) / 1e3, 1)))
# günlük sapmalar (hafta içi), A ve B
deprem["gunluk"] = [dict(tarih=str(i.date()), hg=int(r.hg), gercek_GWh=round(r.gercek / 1e3, 1),
                         sapma_A=round(r.sapma_A * 100, 2), sapma_B=round(r.sapma_B * 100, 2))
                    for i, r in dep_gun.iterrows()]
wd = dep_gun[dep_gun.hg < 5]
deprem["ilk_hafta_ici_gun_sapma_A_aralik"] = [round(float(wd.loc[:"2023-02-10"].sapma_A.min()) * 100, 2),
                                              round(float(wd.loc[:"2023-02-10"].sapma_A.max()) * 100, 2)]
deprem["ilk_hafta_ici_gun_sapma_B_aralik"] = [round(float(wd.loc[:"2023-02-10"].sapma_B.min()) * 100, 2),
                                              round(float(wd.loc[:"2023-02-10"].sapma_B.max()) * 100, 2)]
# Ham karşılaştırma: önceki hafta içi ortalaması ile depremden sonraki ilk hafta içi
onceki = G.loc["2023-01-30":"2023-02-03"].gercek.mean()
ilk = G.loc["2023-02-06":"2023-02-10"].gercek
deprem["ham_onceki_hafta_ici_ort_GWh"] = round(float(onceki) / 1e3, 1)
deprem["ham_ilk_hafta_gunluk_dusus"] = {str(i.date()): round(float(v / onceki - 1) * 100, 2) for i, v in ilk.items()}
ow = G.loc["2023-01-30":"2023-02-03"]
deprem["onceki_hafta_sapma_A_gunluk"] = [round(float(v) * 100, 2) for v in ow.sapma_A]
deprem["onceki_hafta_sapma_A"] = round(float(ow.gercek.sum() / ow.A.sum() - 1) * 100, 2)
deprem["ham_ilk_hafta_ort_dusus"] =round(float(ilk.mean() / onceki - 1) * 100, 2)
# Toplam tüketim azalması (28 gün)
deprem["toplam_acik_A_GWh"] = round(float((dep_gun.gercek - dep_gun.A).sum()) / 1e3, 1)
deprem["toplam_acik_B_GWh"] = round(float((dep_gun.gercek - dep_gun.B).sum()) / 1e3, 1)
# Saatlik: 6 Şubat günü, önceki 4 normal Pazartesi ortalamasına göre
mon = [pd.Timestamp("2023-02-06") - pd.Timedelta(days=7 * i) for i in range(1, 5)]
assert all(G.loc[m, "normal"] == 1 for m in mon)
ref = np.mean([d.loc[str(m.date()), "Tuketim"].values for m in mon], axis=0)
g6 = d.loc["2023-02-06", "Tuketim"].values
s6 = g6 / ref - 1
deprem["6subat_saatlik_sapma_ref4pzt"] = [round(float(v) * 100, 2) for v in s6]
deprem["6subat_saat0_3_ort"] = round(float(s6[0:4].mean()) * 100, 2)
deprem["6subat_saat5_12_ort"] = round(float(s6[5:13].mean()) * 100, 2)
deprem["6subat_saat14_23_ort"] = round(float(s6[14:24].mean()) * 100, 2)
deprem["6subat_en_buyuk_dusus"] = dict(saat=int(np.argmin(s6)), sapma=round(float(s6.min()) * 100, 2))
deprem["6subat_ref_pazartesiler"] = [str(m.date()) for m in mon]
# Gün içi kırılma testi: Δ = ort(sapma, saat 5-23) - ort(sapma, saat 0-3); referans: haftanın aynı gününe denk gelen önceki 4 gün.
# Günlük düzeyi (hava, mevsim) büyük ölçüde ortadan kaldırır; plasebo: tüm normal günler.
H = d.Tuketim.values.reshape(-1, 24)
gunler = G.index
def delta(i):
    ref = H[[i - 7, i - 14, i - 21, i - 28]].mean(axis=0)
    s = H[i] / ref - 1
    return float(s[5:24].mean() - s[0:4].mean())
nor = G.normal.values
plD = np.array([delta(i) for i in range(28, len(gunler))
                if nor[i] and all(nor[i - 7 * k] for k in (1, 2, 3, 4))])
i6 = gunler.get_loc(pd.Timestamp("2023-02-06"))
d6 = delta(i6)
deprem["gun_ici_kirilma"] = dict(
    delta_6subat=round(d6 * 100, 2), plasebo_n=int(len(plD)),
    plasebo_p0_5=round(float(np.quantile(plD, .005)) * 100, 2),
    plasebo_p2_5=round(float(np.quantile(plD, .025)) * 100, 2),
    plasebo_p97_5=round(float(np.quantile(plD, .975)) * 100, 2),
    plasebo_min=round(float(plD.min()) * 100, 2),
    p_deger_tek_yon=round(float(((plD <= d6).sum() + 1) / (len(plD) + 1)), 4),
    sira=int((plD <= d6).sum()))
np.savetxt(os.path.join(CIKTI, "plasebo_gun_ici.txt"), plD)
R["deprem"] = deprem

# ---------- Bayramlar ----------
bay = {}
for ad, (a, b) in BAYRAM_PENCERE.items():
    a, b = pd.Timestamp(a), pd.Timestamp(b)
    w = G.loc[a:b].copy()
    w["B"] = taban_B(a, w.index)
    on = G.loc[a - pd.Timedelta(days=14): a - pd.Timedelta(days=1)]
    resmi = w[w.bayram_gun_no > 0]
    bay[ad] = dict(
        pencere=[str(a.date()), str(b.date())], gun_sayisi=int(len(w)),
        on_donem_normal=bool((on.normal == 1).all()),
        resmi_gun_sapma_A_ort=round(float(resmi.gercek.sum() / resmi.A.sum() - 1) * 100, 2),
        resmi_gun_sapma_B_ort=round(float(resmi.gercek.sum() / resmi.B.sum() - 1) * 100, 2),
        en_dusuk_gun=str(resmi.sapma_A.idxmin().date()), en_dusuk_sapma_A=round(float(resmi.sapma_A.min()) * 100, 2),
        pencere_acik_A_GWh=round(float((w.gercek - w.A).sum()) / 1e3, 1),
        pencere_acik_B_GWh=round(float((w.gercek - w.B).sum()) / 1e3, 1),
        gunluk=[dict(tarih=str(i.date()), hg=int(r.hg), gercek_GWh=round(r.gercek / 1e3, 1),
                     sapma_A=round(r.sapma_A * 100, 2), sapma_B=round(float(r.gercek / r.B - 1) * 100, 2),
                     etiket=("resmi" if r.resmi else "arife" if r.arife else "idari" if r.idari else "hafta sonu"))
                for i, r in w.iterrows()])
R["bayram"] = bay
# Tek günlük resmî tatiller
tek = []
for ds, ad in RESMI_TATIL.items():
    if "Ramazan" in ad or "Kurban" in ad:
        continue
    r = G.loc[ds]
    tek.append(dict(tarih=ds, ad=ad, hg=int(r.hg), sapma_A=round(float(r.sapma_A) * 100, 2)))
R["tek_gun_tatil"] = tek
t = pd.DataFrame(tek)
R["tek_gun_ozet"] = dict(hafta_ici_ort=round(float(t[t.hg < 5].sapma_A.mean()), 2), n_hafta_ici=int((t.hg < 5).sum()),
                         hafta_sonu_ort=round(float(t[t.hg >= 5].sapma_A.mean()), 2), n_hafta_sonu=int((t.hg >= 5).sum()))
# Arife günleri
R["arife"] = [dict(tarih=str(i.date()), hg=int(r.hg), sapma_A=round(float(r.sapma_A) * 100, 2))
              for i, r in G[G.arife == 1].iterrows()]

# ---------- En düşük tüketim günleri ----------
gt = G.gercek
R["en_dusuk"] = {}
for yil in (2023, 2024):
    gy = gt[gt.index.year == yil]
    hy = y[y.index.year == yil]
    s5 = gy.nsmallest(5)
    R["en_dusuk"][str(yil)] = dict(
        gunluk_min_tarih=str(gy.idxmin().date()), gunluk_min_GWh=round(float(gy.min()) / 1e3, 1),
        gunluk_en_dusuk5=[[str(i.date()), round(float(v) / 1e3, 1)] for i, v in s5.items()],
        saatlik_min_zaman=str(hy.idxmin()), saatlik_min_MWh=round(float(hy.min()), 1),
        yil_ort_gunluk_GWh=round(float(gy.mean()) / 1e3, 1))

# ---------- Günlük yük profili (saatlik payların biçimi) ----------
d["pay"] = d.Tuketim / d.groupby("gun").Tuketim.transform("sum")
def profil(maske):
    return d.loc[maske].groupby("saat").pay.mean()
P = pd.DataFrame({
    "normal_hafta_ici": profil((d.normal == 1) & (d.hg < 5)),
    "normal_pazar": profil((d.normal == 1) & (d.hg == 6)),
    "bayram_resmi": profil(d.bayram_gun_no > 0),
})
P.to_csv(os.path.join(CIKTI, "profil.csv"))
R["profil"] = {c: dict(tepe_saat=int(P[c].idxmax()), dip_saat=int(P[c].idxmin()),
                       tepe_dip_orani=round(float(P[c].max() / P[c].min()), 3)) for c in P}
# Hafta sonu karışmasını ayıklamak için yalnızca hafta içine denk gelen bayram günleri
P_hi = profil((d.bayram_gun_no > 0) & (d.hg < 5))
R["profil"]["bayram_hafta_ici_gun_sayisi"] = int(((gun.bayram_gun_no > 0) & (gun.index.dayofweek < 5)).sum())
R["profil"]["kor_bayramHI_pazar"] = round(float(np.corrcoef(P_hi, P.normal_pazar)[0, 1]), 3)
R["profil"]["kor_bayramHI_haftaici"] = round(float(np.corrcoef(P_hi, P.normal_hafta_ici)[0, 1]), 3)
R["profil"]["bayramHI_tepe_saat"] = int(P_hi.idxmax())
R["profil"]["kor_bayram_pazar"] =round(float(np.corrcoef(P.bayram_resmi, P.normal_pazar)[0, 1]), 3)
R["profil"]["kor_bayram_haftaici"] = round(float(np.corrcoef(P.bayram_resmi, P.normal_hafta_ici)[0, 1]), 3)
R["profil"]["bayram_pazar_L1"] = round(float(np.abs(P.bayram_resmi - P.normal_pazar).sum()) * 100, 2)
R["profil"]["haftaici_pazar_L1"] = round(float(np.abs(P.normal_hafta_ici - P.normal_pazar).sum()) * 100, 2)

R["plasebo_A"] = dict(n=int(len(plA)), p2_5=round(float(np.quantile(plA, .025)) * 100, 2),
                      p97_5=round(float(np.quantile(plA, .975)) * 100, 2), std=round(float(plA.std()) * 100, 2))

# Kayıt
G.to_csv(os.path.join(CIKTI, "gunluk_A.csv"))
dep_gun.to_csv(os.path.join(CIKTI, "deprem_gunluk.csv"))
d[["Tuketim", "pred_A", "normal", "ozel", "deprem"]].to_csv(os.path.join(CIKTI, "saatlik_A.csv"))
np.savetxt(os.path.join(CIKTI, "plasebo_A.txt"), plA)
for k in range(4):
    np.savetxt(os.path.join(CIKTI, f"plasebo_B_k{k}.txt"), plasebo_B(k))
with open(os.path.join(CIKTI, "sonuclar_karsi_olgusal.json"), "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1)
print(json.dumps({k: R[k] for k in ["veri", "model_A_uyum", "plasebo_A", "en_dusuk", "profil", "tek_gun_ozet"]}, ensure_ascii=False, indent=1))
print(json.dumps({k: v for k, v in R["deprem"].items() if k not in ("gunluk", "6subat_saatlik_sapma_ref4pzt")}, ensure_ascii=False, indent=1))
for ad, v in bay.items():
    print(ad, {k: v[k] for k in v if k != "gunluk"})
