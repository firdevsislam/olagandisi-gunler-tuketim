"""05 - Bildiride geçen her sayının JSON çıktılarıyla otomatik karşılaştırılması.
Kullanım: python 05_sayi_kontrol.py <cikti_klasoru>
Her satır: (bildirideki değer, JSON'dan hesaplanan değer, açıklama). Fark varsa HATA basar.

Tolerans: LightGBM'in sürümü ve işlemci mimarisi sonuçları çok az değiştirebilir (ör. 4.6.0/arm64 ile 4.7.0/x86-64
arasında en çok 0,1 yüzde puan). Bu yüzden ondalıklı değerler toleransla karşılaştırılır:
yüzde ve puan cinsinden değerlerde 0,15; MWh (RMSE) ve GWh toplamlarında 5. Sayımlar, tarihler ve
evet/hayır kontrolleri birebir karşılaştırılır. Tolerans içinde kalan farklar ayrıca listelenir.
"""
import sys, os, json
C = sys.argv[1] if len(sys.argv) > 1 else "cikti"
R = json.load(open(os.path.join(C, "sonuclar_karsi_olgusal.json"), encoding="utf-8"))
T = json.load(open(os.path.join(C, "sonuclar_tahmin.json"), encoding="utf-8"))
E = json.load(open(os.path.join(C, "sonuclar_ek.json"), encoding="utf-8"))
D, B, tab = R["deprem"], R["bayram"], {t["grup"]: t for t in T["tablo"]}
H = {h["hafta"]: h for h in D["haftalar"]}
idari = [g["sapma_A"] for v in B.values() for g in v["gunluk"] if g["etiket"] == "idari"]
arife_b = [g["sapma_A"] for v in B.values() for g in v["gunluk"] if g["etiket"] == "arife"]
resmi = [v["resmi_gun_sapma_A_ort"] for v in B.values()] + [v["resmi_gun_sapma_B_ort"] for v in B.values()]
K = [
    (17544, R["veri"]["n_saat"], "saat sayısı"), (38019.3, R["veri"]["ort_MWh"], "saatlik ort"),
    (324.32, R["veri"]["yil_toplam_TWh"]["2023"], "2023 TWh"), (342.69, R["veri"]["yil_toplam_TWh"]["2024"], "2024 TWh"),
    (657, R["veri"]["n_normal_gun"], "normal gün"), (46, R["veri"]["n_ozel_gun"], "özel gün"), (28, R["veri"]["n_deprem_gun"], "deprem gün"),
    (3.22, R["model_A_uyum"]["saatlik_MAPE"], "A saatlik MAPE"), (2.93, R["model_A_uyum"]["gunluk_MAPE"], "A günlük MAPE"),
    (3.81, R["model_A_uyum"]["gunluk_sapma_std"], "std"), (-6.92, R["model_A_uyum"]["gunluk_sapma_p2_5"], "p2.5"),
    (8.80, R["model_A_uyum"]["gunluk_sapma_p97_5"], "p97.5"),
    (-25.67, B["Ramazan 2023"]["resmi_gun_sapma_A_ort"], ""), (-27.78, B["Ramazan 2023"]["resmi_gun_sapma_B_ort"], ""),
    (-30.97, B["Ramazan 2023"]["en_dusuk_sapma_A"], ""), (-746.7, B["Ramazan 2023"]["pencere_acik_A_GWh"], ""), (-861.9, B["Ramazan 2023"]["pencere_acik_B_GWh"], ""),
    (-27.90, B["Kurban 2023"]["resmi_gun_sapma_A_ort"], ""), (-23.25, B["Kurban 2023"]["resmi_gun_sapma_B_ort"], ""),
    (-32.45, B["Kurban 2023"]["en_dusuk_sapma_A"], ""), (-1420.8, B["Kurban 2023"]["pencere_acik_A_GWh"], ""), (-907.5, B["Kurban 2023"]["pencere_acik_B_GWh"], ""),
    (-33.39, B["Ramazan 2024"]["resmi_gun_sapma_A_ort"], ""), (-33.93, B["Ramazan 2024"]["resmi_gun_sapma_B_ort"], ""),
    (-34.57, B["Ramazan 2024"]["en_dusuk_sapma_A"], ""), (-1446.1, B["Ramazan 2024"]["pencere_acik_A_GWh"], ""), (-1559.7, B["Ramazan 2024"]["pencere_acik_B_GWh"], ""),
    (-27.09, B["Kurban 2024"]["resmi_gun_sapma_A_ort"], ""), (-23.61, B["Kurban 2024"]["resmi_gun_sapma_B_ort"], ""),
    (-30.92, B["Kurban 2024"]["en_dusuk_sapma_A"], ""), (-1599.2, B["Kurban 2024"]["pencere_acik_A_GWh"], ""), (-1150.5, B["Kurban 2024"]["pencere_acik_B_GWh"], ""),
    (-25.7, round(max(v["resmi_gun_sapma_A_ort"] for v in B.values()), 1), "öz: aralık üst (A)"),
    (-33.4, round(min(v["resmi_gun_sapma_A_ort"] for v in B.values()), 1), "öz: aralık alt (A)"),
    (-17.51, max(arife_b), "arife üst"), (-22.86, min(arife_b), "arife alt"),
    (-8.77, max(idari), "idari üst"), (-13.93, min(idari), "idari alt"),
    (-8.09, R["tek_gun_ozet"]["hafta_ici_ort"], ""), (9, R["tek_gun_ozet"]["n_hafta_ici"], ""),
    (-3.02, R["tek_gun_ozet"]["hafta_sonu_ort"], ""), (4, R["tek_gun_ozet"]["n_hafta_sonu"], ""),
    (565.0, R["en_dusuk"]["2023"]["gunluk_min_GWh"], ""), (570.8, R["en_dusuk"]["2024"]["gunluk_min_GWh"], ""),
    (888.6, R["en_dusuk"]["2023"]["yil_ort_gunluk_GWh"], ""), (936.3, R["en_dusuk"]["2024"]["yil_ort_gunluk_GWh"], ""),
    (64, round(R["en_dusuk"]["2023"]["gunluk_min_GWh"] / R["en_dusuk"]["2023"]["yil_ort_gunluk_GWh"] * 100), "%64"),
    (61, round(R["en_dusuk"]["2024"]["gunluk_min_GWh"] / R["en_dusuk"]["2024"]["yil_ort_gunluk_GWh"] * 100), "%61"),
    ("2023-04-21", R["en_dusuk"]["2023"]["gunluk_min_tarih"], ""), ("2024-04-11", R["en_dusuk"]["2024"]["gunluk_min_tarih"], ""),
    (5, sum(d[0] >= "2024-04-06" and d[0] <= "2024-04-14" for d in R["en_dusuk"]["2024"]["gunluk_en_dusuk5"]), "2024 en düşük 5 gün Ramazan'da"),
    ("2023-04-22 06:00:00", R["en_dusuk"]["2023"]["saatlik_min_zaman"], ""), (19595.4, R["en_dusuk"]["2023"]["saatlik_min_MWh"], ""),
    ("2024-04-11 07:00:00", R["en_dusuk"]["2024"]["saatlik_min_zaman"], ""), (20062.4, R["en_dusuk"]["2024"]["saatlik_min_MWh"], ""),
    (11, R["profil"]["normal_hafta_ici"]["tepe_saat"], ""), (20, R["profil"]["normal_pazar"]["tepe_saat"], ""), (20, R["profil"]["bayram_resmi"]["tepe_saat"], ""),
    (0.965, R["profil"]["kor_bayram_pazar"], ""), (0.761, R["profil"]["kor_bayram_haftaici"], ""),
    (2.3, R["profil"]["bayram_pazar_L1"], ""), (7.2, R["profil"]["haftaici_pazar_L1"], ""),
    (2.80, D["6subat_saat0_3_ort"], ""), (-5.38, D["6subat_saatlik_sapma_ref4pzt"][4], "saat 4"),
    (-8.37, D["6subat_saat5_12_ort"], ""), (-9.79, D["6subat_saat14_23_ort"], ""),
    (18, D["6subat_en_buyuk_dusus"]["saat"], ""), (-12.23, D["6subat_en_buyuk_dusus"]["sapma"], ""),
    (["2023-01-30", "2023-01-23", "2023-01-16", "2023-01-09"], D["6subat_ref_pazartesiler"], "ref pazartesiler"),
    (-11.79, D["gun_ici_kirilma"]["delta_6subat"], ""), (456, D["gun_ici_kirilma"]["plasebo_n"], ""),
    (-8.27, D["gun_ici_kirilma"]["plasebo_min"], ""), (-5.19, D["gun_ici_kirilma"]["plasebo_p2_5"], ""),
    (3.85, D["gun_ici_kirilma"]["plasebo_p97_5"], ""), (0, D["gun_ici_kirilma"]["sira"], "hiçbir plasebo günü"),
    (940.8, D["ham_onceki_hafta_ici_ort_GWh"], ""), (-7.61, D["ham_ilk_hafta_ort_dusus"], ""),
    (-11.02, D["ham_ilk_hafta_gunluk_dusus"]["2023-02-06"], ""), (-5.59, D["ham_ilk_hafta_gunluk_dusus"]["2023-02-09"], ""),
    (-5.59, min(D["ham_ilk_hafta_gunluk_dusus"].values(), key=abs), "en küçük ham düşüş"),
    (3.09, D["onceki_hafta_sapma_A"], ""),
    (-686.8, D["toplam_acik_A_GWh"], ""), (-1434.8, D["toplam_acik_B_GWh"], ""),
    (87, R["plasebo_A"]["n"], ""), (-6.90, R["plasebo_A"]["p2_5"], ""), (8.35, R["plasebo_A"]["p97_5"], ""),
    ([56, 51, 49, 47], [H[k]["plaseboB_n"] for k in (1, 2, 3, 4)], "B plasebo n"),
    ([-4.34, -0.85, -3.72, -1.59], [H[k]["sapma_A"] for k in (1, 2, 3, 4)], "sapma A"),
    ([0.193, 0.807, 0.261, 0.636], [H[k]["plaseboA_p_deger"] for k in (1, 2, 3, 4)], "p A"),
    ([-6.04, -2.41, -6.19, -7.04], [H[k]["sapma_B"] for k in (1, 2, 3, 4)], "sapma B"),
    ([0.140, 0.558, 0.380, 0.479], [H[k]["plaseboB_p_deger"] for k in (1, 2, 3, 4)], "p B"),
    ([-7.69, -10.33, -12.96, -15.32], [H[k]["plaseboB_p2_5"] for k in (1, 2, 3, 4)], "B p2.5"),
    ([9.34, 8.75, 11.97, 17.94], [H[k]["plaseboB_p97_5"] for k in (1, 2, 3, 4)], "B p97.5"),
    (4.3, round(-H[1]["sapma_A"], 1), "öz %4,3"), (6.0, round(-H[1]["sapma_B"], 1), "öz %6,0"),
    ({"normal": 290, "ozel_sonrasi": 50, "ozel": 26}, T["gruplar_gun"], "gün grupları"),
]
for g, vals in {"normal": (6960, 3.54, 3.46, 3.23, 1890, 1965, 1726), "ozel": (624, 20.53, 15.74, 9.18, 7498, 6364, 4351),
                "ozel_sonrasi": (1200, 8.91, 7.54, 4.19, 5487, 3903, 2033), "tum": (8784, 5.48, 4.89, 3.78, 3307, 2832, 2066)}.items():
    t = tab[g]
    K.append((list(vals), [t["n_saat"], t["MAPE_F0"], t["MAPE_F1"], t["MAPE_F2"], t["RMSE_F0"], t["RMSE_F1"], t["RMSE_F2"]], f"Tablo 3 {g}"))
K += [(20.8, T["ozel+sonrasi_saat_payi_%"], ""), (40.2, T["F1_ozel+sonrasi_mutlak_hata_payi_%"], ""),
      (30.0, T["F2_ozel+sonrasi_mutlak_hata_payi_%"], ""),
      ([17.40, 6.56], [T["Ramazan 2024"]["F1"], T["Ramazan 2024"]["F2"]], ""),
      ([20.91, 14.52], [T["Kurban 2024"]["F1"], T["Kurban 2024"]["F2"]], ""),
      ([11.78, 5.73], [T["Ramazan 2024 sonrasi 14 gun"]["F1"], T["Ramazan 2024 sonrasi 14 gun"]["F2"]], ""),
      ([8.39, 3.44], [T["Kurban 2024 sonrasi 14 gun"]["F1"], T["Kurban 2024 sonrasi 14 gun"]["F2"]], ""),
      ([2.97, 0.003], [round(T["DM_F1_vs_F2_tum"][0], 2), round(T["DM_F1_vs_F2_tum"][1], 3)], "DM tüm"),
      ([1.87, 0.062], [round(T["DM_F1_vs_F2_normal"][0], 2), round(T["DM_F1_vs_F2_normal"][1], 3)], "DM normal")]
V = json.load(open(os.path.join(C, "veri_kontrol.json"), encoding="utf-8"))
arife_hi = [g["sapma_A"] for v in B.values() for g in v["gunluk"] if g["etiket"] == "arife" and g["hg"] < 5]
K += [([45.6, 30.6, 23.8], [T["F1_F2_iyilesme_payi_%"][k] for k in ("ozel_sonrasi", "ozel", "normal")], "iyileşme payları"),
      (10, R["profil"]["bayram_hafta_ici_gun_sayisi"], "hafta içi bayram günü"),
      ([0.965, 0.761, 20], [R["profil"]["kor_bayramHI_pazar"], R["profil"]["kor_bayramHI_haftaici"], R["profil"]["bayramHI_tepe_saat"]], "HI profil"),
      ([3, -17.98, -22.86], [len(arife_hi), max(arife_hi), min(arife_hi)], "hafta içi arifeler"),
      (-17.51, [g["sapma_A"] for g in B["Kurban 2024"]["gunluk"] if g["tarih"] == "2024-06-15"][0], "cumartesi arife"),
      ([17544, 0, 0, 0.0, 13], [V["ham_karsilastirma"]["ortak_saat"], V["ham_karsilastirma"]["analizde_olup_hamda_olmayan"],
                               V["ham_karsilastirma"]["hamda_olup_analizde_olmayan"], V["ham_karsilastirma"]["max_mutlak_fark_MWh"],
                               V["ham_karsilastirma"]["ham_dosya"]], "ham EPİAŞ eşleşmesi"),
      ([24.59, 24.65, 22.84, 11.80, 10.45], [T["Kurban 2024 F2 gunluk MAPE"][d] for d in
        ("2024-06-17", "2024-06-18", "2024-06-19", "2024-06-20", "2024-06-21")], "Kurban 2024 F2 günlük MAPE"),
      (True, max(T["Kurban 2024 F2 gunluk MAPE"], key=T["Kurban 2024 F2 gunluk MAPE"].get) in ("2024-06-17", "2024-06-18", "2024-06-19"),
       "Kurban 2024 en büyük F2 hatası bayram 2.-4. gününde"),
      (True, T["gruplar_saat"]["ozel_sonrasi"] > T["gruplar_saat"]["ozel"], "özel sonrası saatler özel günlerden fazla")]
# ---- Revizyonda eklenen değerler ----
Y, KA, KB, F = E["duyarlilik"], E["kis_plasebo_A"], E["kis_plasebo_B"], E["F1_en_buyuk_100"]
K += [(0.0022, D["gun_ici_kirilma"]["p_deger_tek_yon"], "p = 1/457"), (round(1 / 457, 4), D["gun_ici_kirilma"]["p_deger_tek_yon"], "1/457"),
      ([21, -2.50, 3.30, False, 0.045], [KA["n"], KA["p2_5"], KA["p97_5"], KA["ilk_hafta_aralik_icinde"], KA["ilk_hafta_p"]], "kış plasebo A"),
      ([17, -4.87, 3.50, False, 0.056], [KB[0]["n"], KB[0]["p2_5"], KB[0]["p97_5"], KB[0]["aralik_icinde"], KB[0]["p"]], "kış plasebo B 1. hafta"),
      ([False, False], [KA["haftalar"][2]["aralik_icinde"], KB[2]["aralik_icinde"]], "kış plasebo 3. hafta aralık dışı"),
      (round(1 / 22, 3), KA["ilk_hafta_p"], "en küçük p (A, kış)"), (round(1 / 18, 3), KB[0]["p"], "en küçük p (B, kış)"),
      ([-12.69, 2.56, -15.38, 1.65], E["ters_cevirme_ilk_hafta"]["A"] + E["ters_cevirme_ilk_hafta"]["B"], "ters çevirme aralıkları"),
      ([-33.39, -4.34, -6.04, -11.79], [Y["temel"]["ramazan2024_A"], Y["temel"]["deprem1_A"], Y["B_on_14"]["deprem1_B"], Y["delta_ref_4"]["delta"]], "duyarlılık temel"),
      ([-33.40, -4.42, -33.38, -4.31], [Y["agac_300"]["ramazan2024_A"], Y["agac_300"]["deprem1_A"], Y["agac_1200"]["ramazan2024_A"], Y["agac_1200"]["deprem1_A"]], "ağaç"),
      ([-33.60, -4.48, -33.19, -4.12], [Y["yaprak_31"]["ramazan2024_A"], Y["yaprak_31"]["deprem1_A"], Y["yaprak_127"]["ramazan2024_A"], Y["yaprak_127"]["deprem1_A"]], "yaprak"),
      ([-5.47, -5.66], [Y["B_on_21"]["deprem1_B"], Y["B_on_28"]["deprem1_B"]], "B ön dönem"),
      ([-11.56, -11.43], [Y["delta_ref_3"]["delta"], Y["delta_ref_6"]["delta"]], "Δ referansı"),
      (True, all(v["deprem1_A_aralik_icinde"] for k, v in Y.items() if "deprem1_A" in v), "A: hiçbir seçenekte aralık dışı değil"),
      (True, all(v["deprem1_B_aralik_icinde"] for k, v in Y.items() if "deprem1_B" in v), "B: hiçbir seçenekte aralık dışı değil"),
      (True, all(v["tum_plasebolardan_kucuk"] for k, v in Y.items() if k.startswith("delta_ref")), "Δ her seçenekte tüm plasebolardan küçük"),
      ([88, 1775, 1865], [F["ay_dagilimi"]["7"], F["F1_RMSE_ilk100_haric"], F["F0_RMSE_ilk100_haric"]], "F1 en büyük 100 saat"),
      ("2024-07-23 14:00:00", R["veri"]["maks_zaman"], "en yüksek saat"), (57772.4, R["veri"]["maks_MWh"], "en yüksek saat MWh"),
      (["Ramazan 2023", "Kurban 2023", "Ramazan 2024"], E["haziran2024_egitimdeki_bayramlar"], "Haziran 2024 eğitimindeki bayramlar"),
      (True, E["temel_02_ile_ayni"], "08 temel = 02")]
B2 = json.load(open(os.path.join(C, "sonuclar_bolge_payi.json"), encoding="utf-8"))
K += [(17.3, round(B2["bolge_pay_yuzde"], 1), "11 ilin 2022 tüketim payı"), (11, B2["il_sayisi"], "il sayısı"),
      (-8.99, E["6subat_saat5_23_ort"], "05.00-24.00 ortalama sapma"),
      (True, 0.4 < abs(E["6subat_saat5_23_ort"]) / B2["bolge_pay_yuzde"] < 0.6, "düşüş payın yaklaşık yarısı")]
import pandas as pd
_t = pd.read_csv(os.path.join(C, "F1_normal_en_buyuk_100.csv"))
K += [(96, int((_t.Tuketim > _t.F1).sum()), "100 saatin 96'sında eksik tahmin")]
TOL_YUZDE, TOL_ENERJI = 0.15, 5.0
ENERJI_INT = ("Tablo 3", "F1 en büyük 100 saat")  # bu satırlardaki tam sayılar MWh cinsinden RMSE değerleridir


def karsilastir(b, g, ad):
    """(eşit mi, tolerans kullanıldı mı) döndürür."""
    if isinstance(b, (list, tuple)):
        if not isinstance(g, (list, tuple)) or len(b) != len(g):
            return False, False
        r = [karsilastir(x, y, ad) for x, y in zip(b, g)]
        return all(x for x, _ in r), any(t for _, t in r)
    if isinstance(b, bool) or isinstance(g, bool) or isinstance(b, str):
        return b == g, False
    if isinstance(b, (int, float)) and isinstance(g, (int, float)):
        if b == g:
            return True, False
        if isinstance(b, float):
            tol = TOL_YUZDE if abs(b) < 100 else TOL_ENERJI
        elif any(k in ad for k in ENERJI_INT) and abs(b) >= 100:
            tol = TOL_ENERJI
        else:
            return False, False
        return abs(b - g) <= tol + 1e-9, True
    return b == g, False

# ---- 2. tur revizyonunda eklenen değerler ----
MP, GK = E["mevsim_plasebo_A"], E["genis_kis_plasebo_A"]
_diger = [MP[m]["std"] for m in ("İlkbahar", "Yaz", "Sonbahar")]
_ham, _dA, _dB = D["ham_ilk_hafta_ort_dusus"], H[1]["sapma_A"], H[1]["sapma_B"]
K += [(1.81, MP["Kış (aralık–şubat)"]["std"], "kış plasebo std"),
      ([3.7, 4.1], [round(min(_diger), 1), round(max(_diger), 1)], "diğer mevsimler std aralığı"),
      ([37, 0.053, 0.105], [GK["kasim_mart"]["n"], GK["kasim_mart"]["p_haftalar"][0], GK["kasim_mart"]["p_haftalar"][2]], "kasım–mart plasebo"),
      ([45, 0.043, 0.087], [GK["ekim_mart"]["n"], GK["ekim_mart"]["p_haftalar"][0], GK["ekim_mart"]["p_haftalar"][2]], "ekim–mart plasebo"),
      (0.48, E["plasebo_gecikme1_korelasyon"]["tum_plasebo_haftalari"], "plasebo gecikme-1 korelasyonu"),
      ([1.3, 1.8], [round(_ham / _dB, 1), round(_ham / _dA, 1)], "ham / karşı-olgusal oranı"),
      ]


hata, tolerans = 0, []
for beklenen, gercek, ad in K:
    esit, tol = karsilastir(beklenen, gercek, ad)
    if not esit:
        hata += 1
        print("HATA:", ad, "bildiri:", beklenen, "kod:", gercek)
    elif tol:
        tolerans.append(f"{ad}: bildiri {beklenen}, kod {gercek}")
for t in tolerans:
    print("tolerans içinde:", t)
print(f"{len(K)} kontrol, {hata} hata, {len(tolerans)} kontrol tolerans içinde farklı")
