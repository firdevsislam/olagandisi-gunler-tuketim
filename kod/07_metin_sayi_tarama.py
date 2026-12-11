"""07 - LaTeX metnindeki TÜM sayıları tarar; JSON çıktılarından türetilen değer havuzunda
ya da açıkça tanımlı sabitler listesinde olmayanları raporlar (elle incelenmek üzere).
Kullanım: python 07_metin_sayi_tarama.py <bildiri.tex> <cikti_klasoru>
"""
import sys, os, re, json

TEX, C = sys.argv[1:3]
s = open(TEX, encoding="utf-8").read()
govde = s[s.index("\\begin{abstract}"):s.index("\\begin{thebibliography}")]
govde = re.sub(r"\\(cite|ref|label|includegraphics)(\[[^\]]*\])?\{[^}]*\}", " ", govde)
govde = govde.replace("{,}", ",")  # LaTeX matematik kipindeki ondalık virgül: 11{,}79 -> 11,79
govde = re.sub(r"\\begin\{equation\}.*?\\end\{equation\}", " ", govde, flags=re.S)

havuz = set()
def ekle(v):
    if isinstance(v, bool):
        return
    if isinstance(v, (int, float)):
        for x in (v, -v, abs(v)):
            for nd in (0, 1, 2, 3):
                t = f"{abs(x):,.{nd}f}".replace(",", "X").replace(".", ",").replace("X", ".")
                havuz.add(t)
                havuz.add(f"{abs(x):.{nd}f}")  # İngilizce özet
    elif isinstance(v, dict):
        for w in v.values():
            ekle(w)
    elif isinstance(v, (list, tuple)):
        for w in v:
            ekle(w)
for f in ("sonuclar_karsi_olgusal.json", "sonuclar_tahmin.json", "veri_kontrol.json", "sonuclar_ek.json", "sonuclar_bolge_payi.json"):
    ekle(json.load(open(os.path.join(C, f), encoding="utf-8")))
R = json.load(open(os.path.join(C, "sonuclar_karsi_olgusal.json"), encoding="utf-8"))
# türetilmiş değerler (bildiride açıklanan basit işlemler)
ekle([64, 61, 13, 3, 10, 9, 4, 1, 2, 3, 4, 5])
import pandas as pd
_t = pd.read_csv(os.path.join(C, "F1_normal_en_buyuk_100.csv"))
ekle([int((_t.Tuketim > _t.F1).sum())])

SABIT = {  # yöntem parametreleri, takvim ve tanım sayıları
    "2022", "2023", "2024", "2025", "2026", "2011", "2019", "1981", "17.544", "17,544", "731", "28", "14", "48", "72", "168", "336",
    "600", "0,03", "63", "42", "5", "4", "19", "3", "7", "9", "11", "13", "1", "2", "6", "8", "10", "12", "15", "16",
    "17", "18", "20", "21", "22", "23", "24", "25", "26", "27", "29", "30", "31", "457", "0,002", "3,5", "4.7.0", "7,7", "7,6",
    "04.17", "13.24", "04:17", "00.00", "04.00", "05.00", "13.00", "14.00", "24.00", "11.00", "12.00", "20.00", "21.00",
    "18.00", "19.00", "06.00", "07.00", "23.00", "03.00", "80", "6", "100", "95",
    "12.30", "35", "300", "1200", "127", "31",  # GÖP kapanış saati, gecikme gerekçesi, duyarlılık seçenekleri
}
sayilar = re.findall(r"(?<![\w.,])(\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:[.,:]\d+)*)", govde)
eslesmeyen = sorted({n for n in sayilar if n not in havuz and n not in SABIT})
print(f"metinde {len(sayilar)} sayı; havuzda/sabitlerde olmayan {len(eslesmeyen)} değer:")
print(eslesmeyen)
