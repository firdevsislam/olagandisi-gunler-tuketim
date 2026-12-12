# Olağandışı Günlerin Türkiye Saatlik Elektrik Tüketimine Etkisi

**6 Şubat 2023 Depremleri ve Dini Bayramlar için Karşı-Olgusal Analiz**
Firdevs İslam Doğancı (Fırat Üniversitesi, Fen Bilimleri Enstitüsü), Ferhat Uçar (Fırat Üniversitesi, Teknoloji Fakültesi)

Bu depo, bildirideki tüm sayıları, tabloları ve şekilleri üreten analiz betiklerini ve bunların çıktılarını içerir.
Bildirideki her sayı `cikti/*.json` dosyalarından gelir; `kod/05_sayi_kontrol.py` bu eşleşmeyi otomatik olarak denetler.

*English summary below.*

## Veri

Veri dosyaları depoda yer almaz; aşağıdaki kaynaklardan indirilip `veri/` klasörüne konmalıdır (klasör depoda boş durur).

| Dosya | Kaynak | İndirme tarihi |
|---|---|---|
| `veri/ham/2023_Aylik_Veriler/Gercek_Zamanli_Tuketim-*.csv` (12 aylık dosya) | EPİAŞ Şeffaflık Platformu, Gerçek Zamanlı Tüketim — https://seffaflik.epias.com.tr/ | 14 Ağustos 2026 |
| `veri/ham/epias_2024.csv` (2024 yılı) | Aynı kaynak | 14 Ağustos 2026 |
| `veri/tuketim_2023_2024_saatlik.csv` | Ham dosyaların birleştirilmesiyle elde edilen 17.544 saatlik seri (sütunlar: `Zaman`, `Tuketim`) | — |
| `veri/epdk_2022_sector_report_en.docx` | EPDK, *Electricity Market Sector Report 2022*, Tablo 1.14 — https://www.epdk.gov.tr/Detay/Icerik/3-0-24/elektrikyillik-sektor-raporu | 11 Aralık 2026 |

`kod/06_veri_kontrol.py`, analiz serisinin ham EPİAŞ dosyalarıyla saat saat aynı olduğunu doğrular.

## Kurulum

    python -m pip install -r requirements.txt

Test ortamı: Linux x86-64, Python 3.13.18, `requirements.txt` içindeki sürümler (pandas 3.0.5, numpy 2.5.3, LightGBM 4.7.0, scipy 1.18.1, matplotlib 3.11.2, python-docx 1.2.0).
Başka bir işletim sistemi, işlemci mimarisi (ör. Apple Silicon/arm64) veya LightGBM sürümünde model çıktıları ondalığın son basamaklarında farklılaşabilir. Bu nedenle `05_sayi_kontrol.py` toleranslı karşılaştırma yapar: yüzde değerlerinde 0,15 puan, RMSE'de 5 MWh, GWh toplamlarında 5 GWh. Gözlem sayıları, tarihler ve evet/hayır sonuçları birebir aranır. Tolerans içinde kalan farklar ayrıca listelenir.

## Çalıştırma sırası

    python kod/06_veri_kontrol.py  veri/tuketim_2023_2024_saatlik.csv veri/ham cikti/veri_kontrol.json
    python kod/02_karsi_olgusal.py veri/tuketim_2023_2024_saatlik.csv cikti   # Yöntem A ve B, plasebo, deprem, bayram, profil
    python kod/03_tahmin.py        veri/tuketim_2023_2024_saatlik.csv cikti   # 2024 gün öncesi tahmin deneyi (F0, F1, F2), DM testi
    python kod/08_ek_analizler.py  veri/tuketim_2023_2024_saatlik.csv cikti   # kış ve mevsim plaseboları, ters çevirme aralığı, duyarlılık (~7 dk)
    python kod/09_bolge_payi.py    veri/epdk_2022_sector_report_en.docx cikti # 11 ilin 2022 tüketim payı
    python kod/04_sekiller.py      veri/tuketim_2023_2024_saatlik.csv cikti sekil
    python kod/05_sayi_kontrol.py  cikti                                      # bildirideki 150 değeri JSON çıktılarıyla karşılaştırır

`kod/07_metin_sayi_tarama.py`, bildiri metnindeki tüm sayıları JSON çıktılarıyla tarar (bildiri metni bu depoda yoktur).

| Betik | Ne yapar |
|---|---|
| `takvim.py` | Resmî tatil, arife, idari izin, bayram ve deprem pencereleri |
| `02_karsi_olgusal.py` | Karşı-olgusal tüketim (Yöntem A: LightGBM, Yöntem B: yerel taban çizgisi), plasebo testleri, gün içi kırılma |
| `03_tahmin.py` | 2024 gün öncesi tahmin deneyi, Diebold-Mariano testi |
| `04_sekiller.py` | Bildirideki 5 şekil (PDF ve PNG) |
| `05_sayi_kontrol.py` | Bildirideki sayıların JSON çıktılarıyla otomatik karşılaştırılması |
| `06_veri_kontrol.py` | Veri temizliği ve ham dosyalarla birebir karşılaştırma |
| `07_metin_sayi_tarama.py` | LaTeX metnindeki sayıların taranması |
| `08_ek_analizler.py` | Kış plasebosu, mevsimlere göre plasebo dağılımı, genişletilmiş kış tanımları (kasım–mart, ekim–mart), plasebo ters çevirme aralığı, duyarlılık analizi, F1'in en büyük hataları |
| `09_bolge_payi.py` | Depremden etkilenen 11 ilin faturalanan tüketim payı (EPDK 2022) |

p değerleri (r + 1) / (n + 1) kuralıyla hesaplanır. Rastgelelik sabittir (seed 42); yukarıdaki test ortamında iki bağımsız çalıştırmada JSON çıktıları birebir aynı çıkmıştır.

## English summary

Analysis code for the paper *Effect of Unusual Days on Türkiye's Hourly Electricity Consumption: A Counterfactual Analysis of the 6 February 2023 Earthquakes and Religious Holidays*. Data are not redistributed: download the hourly real-time consumption series (2023–2024) from the EPİAŞ Transparency Platform and the EPDK Electricity Market Sector Report 2022, place them under `veri/` as listed above, install `requirements.txt` (tested on Linux x86-64 with Python 3.13) and run the scripts in the order shown. `kod/05_sayi_kontrol.py` uses tolerances (0.15 pp for percentages, 5 MWh for RMSE, 5 GWh for totals) to absorb small platform differences. Every number in the paper is read from `cikti/*.json`, and `kod/05_sayi_kontrol.py` checks them automatically.

## Lisans

MIT (bkz. `LICENSE`).
