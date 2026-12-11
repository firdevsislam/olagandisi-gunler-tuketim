"""Takvim: resmî tatiller, arife, idari izin (köprü) günleri ve olay pencereleri.

Kaynaklar (bildiride atıf verilir):
- Resmî tatiller: 2429 sayılı Kanun; tarihler `holidays` paketi (TR) ile çapraz kontrol edildi.
- İdari izinler: 2023 Kurban (26-27 Haziran), 2024 Ramazan (8 Nisan + 9 Nisan arife),
  2024 Kurban (20-21 Haziran) Cumhurbaşkanı açıklamalarıyla ilan edildi. 2023 Ramazan'da idari izin yok.
"""
import pandas as pd

RESMI_TATIL = {  # tam gün resmî tatiller (dini bayram günleri dahil)
    "2023-01-01": "Yılbaşı", "2023-04-21": "Ramazan 1", "2023-04-22": "Ramazan 2",
    "2023-04-23": "Ramazan 3 / 23 Nisan", "2023-05-01": "1 Mayıs", "2023-05-19": "19 Mayıs",
    "2023-06-28": "Kurban 1", "2023-06-29": "Kurban 2", "2023-06-30": "Kurban 3",
    "2023-07-01": "Kurban 4", "2023-07-15": "15 Temmuz", "2023-08-30": "30 Ağustos",
    "2023-10-29": "29 Ekim",
    "2024-01-01": "Yılbaşı", "2024-04-10": "Ramazan 1", "2024-04-11": "Ramazan 2",
    "2024-04-12": "Ramazan 3", "2024-04-23": "23 Nisan", "2024-05-01": "1 Mayıs",
    "2024-05-19": "19 Mayıs", "2024-06-16": "Kurban 1", "2024-06-17": "Kurban 2",
    "2024-06-18": "Kurban 3", "2024-06-19": "Kurban 4", "2024-07-15": "15 Temmuz",
    "2024-08-30": "30 Ağustos", "2024-10-29": "29 Ekim",
}
ARIFE = {  # öğleden sonra yarım gün tatil
    "2023-04-20": "Ramazan arife", "2023-06-27": "Kurban arife", "2023-10-28": "29 Ekim arife",
    "2024-04-09": "Ramazan arife", "2024-06-15": "Kurban arife", "2024-10-28": "29 Ekim arife",
}
IDARI_IZIN = {  # kamu için idari izin (köprü) günleri
    "2023-06-26": "Kurban idari izin", "2024-04-08": "Ramazan idari izin",
    "2024-06-20": "Kurban idari izin", "2024-06-21": "Kurban idari izin",
}
# Bayram tatil pencereleri (hafta sonları dahil; kamu için toplam tatil süresi)
BAYRAM_PENCERE = {
    "Ramazan 2023": ("2023-04-20", "2023-04-23"),
    "Kurban 2023": ("2023-06-24", "2023-07-02"),
    "Ramazan 2024": ("2024-04-06", "2024-04-14"),
    "Kurban 2024": ("2024-06-15", "2024-06-23"),
}
DEPREM_PENCERE = ("2023-02-06", "2023-03-05")  # 28 gün; analiz dışı bırakılan olay penceresi


def gun_tablosu(gunler: pd.DatetimeIndex) -> pd.DataFrame:
    """Her gün için özel gün bayrakları ve 'normal gün' göstergesi."""
    g = pd.DataFrame(index=pd.DatetimeIndex(gunler).normalize().unique())
    s = g.index.strftime("%Y-%m-%d")
    g["resmi"] = s.isin(list(RESMI_TATIL)).astype(int)
    g["arife"] = s.isin(list(ARIFE)).astype(int)
    g["idari"] = s.isin(list(IDARI_IZIN)).astype(int)
    g["bayram_pencere"] = 0
    g["bayram_gun_no"] = 0
    for ad, (a, b) in BAYRAM_PENCERE.items():
        g.loc[a:b, "bayram_pencere"] = 1
    for d, ad in RESMI_TATIL.items():
        if "Ramazan" in ad or "Kurban" in ad:
            g.loc[d, "bayram_gun_no"] = int(ad.split()[1])
    g["deprem"] = 0
    g.loc[DEPREM_PENCERE[0]:DEPREM_PENCERE[1], "deprem"] = 1
    g["ozel"] = ((g.resmi + g.arife + g.idari + g.bayram_pencere) > 0).astype(int)
    g["normal"] = ((g.ozel == 0) & (g.deprem == 0)).astype(int)
    return g
