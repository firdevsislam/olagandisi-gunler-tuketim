"""09 - Depremden doğrudan etkilenen 11 ilin 2022 faturalanan elektrik tüketimindeki payı.

Kaynak: EPDK, Electricity Market Sector Report 2022, Tablo 1.14 "Distribution of Invoiced Consumption by
Province (MWh - %)" (EPDK sitesinden indirilen .docx).
Kullanım: python 09_bolge_payi.py <epdk_2022_rapor.docx> <cikti_klasoru>
"""
import sys, os, json
import docx
from docx.table import Table
from docx.text.paragraph import Paragraph

RAPOR, CIKTI = sys.argv[1:3]
ILLER = ["KAHRAMANMARAŞ", "HATAY", "GAZİANTEP", "MALATYA", "ADIYAMAN", "OSMANİYE",
         "ADANA", "DİYARBAKIR", "KİLİS", "ŞANLIURFA", "ELAZIĞ"]  # SBB 2023 deprem raporundaki 11 il

d = docx.Document(RAPOR)
ogeler = []
for ch in d.element.body.iterchildren():
    tag = ch.tag.split("}")[1]
    ogeler.append(Paragraph(ch, d) if tag == "p" else Table(ch, d) if tag == "tbl" else None)
tablo = None
for i, o in enumerate(ogeler):
    if isinstance(o, Paragraph) and "Distribution of Invoiced Consumption by Province (MWh" in o.text and "\t" not in o.text:
        tablo = next(x for x in ogeler[i + 1:i + 4] if isinstance(x, Table))
        break
assert tablo is not None, "Tablo 1.14 bulunamadı"
satir = [[c.text.strip() for c in r.cells] for r in tablo.rows]
assert satir[0][0] == "PROVINCE" and satir[0][3] == "Total (MWh)"
sayi = lambda t: float(t.replace(".", "").replace(",", "."))
toplam = {r[0]: sayi(r[3]) for r in satir[1:]}
genel = toplam["Grand Total"]
# İl satırlarının toplamı genel toplamı vermeli (İstanbul'un alt satırları hariç)
il_toplam = sum(v for k, v in toplam.items() if k not in ("Grand Total", "İSTANBUL (EUROPE)", "İSTANBUL (ANATOLIA)"))
assert abs(il_toplam - genel) / genel < 1e-6, (il_toplam, genel)
bolge = {il: toplam[il] for il in ILLER}
R = dict(kaynak="EPDK Electricity Market Sector Report 2022, Tablo 1.14 (faturalanan tüketim)",
         il_sayisi=len(bolge), il_MWh={k: round(v, 2) for k, v in bolge.items()},
         il_pay_yuzde={k: round(v / genel * 100, 2) for k, v in bolge.items()},
         bolge_toplam_TWh=round(sum(bolge.values()) / 1e6, 2), turkiye_toplam_TWh=round(genel / 1e6, 2),
         bolge_pay_yuzde=round(sum(bolge.values()) / genel * 100, 2))
with open(os.path.join(CIKTI, "sonuclar_bolge_payi.json"), "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=1)
print(json.dumps(R, ensure_ascii=False, indent=1))
