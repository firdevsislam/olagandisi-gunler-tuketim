"""06 - Veri temizliği ve kaynağa uygunluk denetimi.
Kullanım: python 06_veri_kontrol.py <analiz_csv> <ham_klasor> <cikti_json>
<ham_klasor>: EPİAŞ'tan indirilen ham dosyalar (2023 aylık + epias_2024.csv).
"""
import sys, glob, os, json
import numpy as np
import pandas as pd

CSV, HAM, OUT = sys.argv[1:4]
R = {}
df = pd.read_csv(CSV, parse_dates=["Zaman"]).set_index("Zaman")
y = df.Tuketim

# 1) Yapısal denetim
tam = pd.date_range("2023-01-01", "2024-12-31 23:00", freq="h")
R["yapi"] = dict(satir=len(df), beklenen=len(tam), eksik_saat=int(len(tam.difference(df.index))),
                 fazla_saat=int(len(df.index.difference(tam))), tekrar=int(df.index.duplicated().sum()),
                 nan=int(y.isna().sum()), sifir_negatif=int((y <= 0).sum()),
                 gunluk_24_saat=bool((y.groupby(y.index.date).size() == 24).all()))

# 2) Ham EPİAŞ dosyalarıyla karşılaştırma
def oku(f):
    h = pd.read_csv(f, sep=";", encoding="utf-8-sig", dtype=str)
    h.columns = ["Tarih", "Saat", "MWh"]
    h["Zaman"] = pd.to_datetime(h.Tarih + " " + h.Saat, format="%d.%m.%Y %H:%M")
    h["MWh"] = h.MWh.str.replace(".", "", regex=False).str.replace(",", ".", regex=False).astype(float)
    return h.set_index("Zaman").MWh
dosyalar = sorted(glob.glob(os.path.join(HAM, "2023_Aylik_Veriler", "*.csv"))) + [os.path.join(HAM, "epias_2024.csv")]
ham = pd.concat([oku(f) for f in dosyalar]).sort_index()
ortak = y.index.intersection(ham.index)
fark = (y.loc[ortak] - ham.loc[ortak]).abs()
R["ham_karsilastirma"] = dict(ham_dosya=len(dosyalar), ham_satir=int(len(ham)), ham_tekrar=int(ham.index.duplicated().sum()),
                              ortak_saat=int(len(ortak)), analizde_olup_hamda_olmayan=int(len(y.index.difference(ham.index))),
                              hamda_olup_analizde_olmayan=int(len(ham.index.difference(y.index))),
                              max_mutlak_fark_MWh=round(float(fark.max()), 4), farkli_saat_0_01=int((fark > 0.01).sum()))

# 3) Aykırı değer taraması: aynı saat ve haftanın günü için 4 haftalık hareketli medyandan sapma
d = df.copy(); d["saat"] = d.index.hour; d["hg"] = d.index.dayofweek
med = d.groupby(["hg", "saat"]).Tuketim.transform(lambda s: s.rolling(9, center=True, min_periods=5).median())
oran = d.Tuketim / med - 1
ay = oran[np.abs(oran) > 0.20]
ayg = ay.groupby(ay.index.date).agg(["size", "min"])
R["aykiri"] = dict(esik="aynı haftagünü-saatin ±4 haftalık medyanından %20'den fazla sapma",
                   saat_sayisi=int(len(ay)), gun_sayisi=int(len(ayg)),
                   gunler=[[str(k), int(v["size"]), round(float(v["min"]) * 100, 1)] for k, v in ayg.iterrows()])
# ardışık saat sıçramaları
dy = y.pct_change().abs()
R["sicrama"] = dict(max_ardisik_degisim_yuzde=round(float(dy.max()) * 100, 2), zaman=str(dy.idxmax()),
                    p99_9=round(float(dy.quantile(0.999)) * 100, 2))
# sabit (donmuş) değer kontrolü
R["ardisik_ayni_deger_max"] = int(y.groupby((y != y.shift()).cumsum()).size().max())
json.dump(R, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in R.items()}, ensure_ascii=False, indent=1))
