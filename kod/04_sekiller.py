"""04 - Bildiri şekilleri. Yalnızca 02 ve 03'ün ürettiği dosyalardan çizer.
Kullanım: python 04_sekiller.py <veri.csv> <cikti_klasoru> <sekil_klasoru>
"""
import sys, os, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from takvim import BAYRAM_PENCERE, DEPREM_PENCERE

VERI, CIKTI, SEK = sys.argv[1:4]
os.makedirs(SEK, exist_ok=True)
C1, C2, C3, GRI, KOYU = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": KOYU, "xtick.color": "#444444",
                     "ytick.color": "#444444", "axes.grid": True, "grid.color": "#e6e6e6",
                     "grid.linewidth": 0.6, "savefig.dpi": 300, "figure.dpi": 150,
                     "pdf.fonttype": 42, "ps.fonttype": 42})  # PDF'de gömülü TrueType yazı tipi (IEEE uyumu)


def kaydet(fig, ad):
    """Her şekli vektörel PDF (LaTeX için) ve 600 dpi PNG (Word için) olarak kaydeder."""
    fig.savefig(os.path.join(SEK, f"{ad}.pdf"))
    fig.savefig(os.path.join(SEK, f"{ad}.png"), dpi=600)  # Word sürümü için 600 dpi
    plt.close(fig)
from matplotlib.ticker import FuncFormatter
def tr_sayi(x, _=None):
    """Türkçe sayı biçimi: binlik nokta, ondalık virgül."""
    if abs(x - round(x)) < 1e-9:
        return f"{int(round(x)):,}".replace(",", ".").replace("-", "\u2212")
    t = f"{x:.2f}".rstrip("0")  # yuvarlama yapmadan en fazla iki ondalık
    return t.replace(".", ",").replace("-", "\u2212")
TRF = FuncFormatter(tr_sayi)
def tr_eksen(ax, x=False):
    ax.yaxis.set_major_formatter(TRF)
    if x:
        ax.xaxis.set_major_formatter(TRF)
R = json.load(open(os.path.join(CIKTI, "sonuclar_karsi_olgusal.json"), encoding="utf-8"))
T = json.load(open(os.path.join(CIKTI, "sonuclar_tahmin.json"), encoding="utf-8"))
G = pd.read_csv(os.path.join(CIKTI, "gunluk_A.csv"), index_col=0, parse_dates=True)

# Şekil 1: günlük tüketim, olay pencereleri
fig, ax = plt.subplots(figsize=(7.0, 2.6))
ax.plot(G.index, G.gercek / 1e3, color=C1, lw=0.9, label="Gerçekleşen")
ax.plot(G.index, G.A / 1e3, color=GRI, lw=0.9, ls="--", label="Karşı-olgusal (Yöntem A)")
for ad, (a, b) in BAYRAM_PENCERE.items():
    ax.axvspan(pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(days=1), color=C2, alpha=0.18, lw=0)
    ax.text(pd.Timestamp(a), 1325, ad.replace(" ", "\n"), fontsize=6.5, color="#444444", va="top")
ax.axvspan(pd.Timestamp(DEPREM_PENCERE[0]), pd.Timestamp(DEPREM_PENCERE[1]) + pd.Timedelta(days=1), color=C3, alpha=0.2, lw=0)
ax.text(pd.Timestamp(DEPREM_PENCERE[0]), 1325, "Deprem\npenceresi", fontsize=6.5, color="#444444", va="top")
ax.set_ylabel("Günlük tüketim (GWh)")
ax.set_ylim(520, 1330)
tr_eksen(ax)
assert G.gercek.max() / 1e3 < 1270
ax.legend(loc="lower center", bbox_to_anchor=(0.43, 0.0), frameon=False, ncol=2, fontsize=7, columnspacing=1.0, handlelength=1.6)
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%m.%Y"))
fig.tight_layout()
kaydet(fig, "gunluk_tuketim")

# Şekil 4: deprem (a) günlük sapma A ve B, plasebo bandı; (b) gün içi kırılma plasebo dağılımı
D = pd.read_csv(os.path.join(CIKTI, "deprem_gunluk.csv"), index_col=0, parse_dates=True)
pre = G.loc["2023-01-09":"2023-03-26"]
plD = np.loadtxt(os.path.join(CIKTI, "plasebo_gun_ici.txt")) * 100
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1.6, 1]})
lo, hi = R["model_A_uyum"]["gunluk_sapma_p2_5"], R["model_A_uyum"]["gunluk_sapma_p97_5"]
ax[0].axhspan(lo, hi, color="#eeeeee", lw=0, label="Normal hafta içi günler, %95 aralık (A)")
ax[0].plot(pre.index, pre.sapma_A * 100, color=C1, lw=1.2, marker="o", ms=2.5, label="Yöntem A")
ax[0].plot(D.index, D.sapma_B * 100, color=C2, lw=1.2, marker="s", ms=2.5, label="Yöntem B")
ax[0].axvline(pd.Timestamp("2023-02-06 04:17"), color=KOYU, lw=0.8)
ax[0].axhline(0, color="#888888", lw=0.6)
ax[0].set_ylabel("Günlük sapma (%)")
tr_eksen(ax[0])
ax[0].legend(frameon=False, fontsize=6.5, loc="upper right")
ax[0].set_title("(a) Günlük sapma, 9 Oca – 26 Mar 2023", fontsize=8, loc="left")
for lab in ax[0].get_xticklabels():
    lab.set_rotation(0)
ax[0].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d.%m"))
ax[1].hist(plD, bins=40, color=GRI, edgecolor="white", linewidth=0.4)
d6 = R["deprem"]["gun_ici_kirilma"]["delta_6subat"]
ax[1].axvline(d6, color=C2, lw=1.6)
ax[1].text(d6 + 0.3, ax[1].get_ylim()[1] * 0.85, "6 Şubat\n" + f"{d6:.2f}".replace(".", ",").replace("-", "\u2212") + " puan", color=KOYU, fontsize=7)
ax[1].set_xlabel("Gün içi kırılma Δ (yüzde puan)")
ax[1].set_ylabel("Gün sayısı")
tr_eksen(ax[1], x=True)
ax[1].set_title(f"(b) Plasebo: {len(plD)} normal gün", fontsize=8, loc="left")
fig.tight_layout()
kaydet(fig, "deprem")

# Şekil 2: bayram pencereleri günlük sapma (A)
fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.3), sharey=True, gridspec_kw={"width_ratios": [4, 9, 9, 9]})
renk = {"resmi": C2, "arife": "#f2a600", "idari": C3, "hafta sonu": GRI}
for ax, (ad, v) in zip(axs, R["bayram"].items()):
    g = pd.DataFrame(v["gunluk"])
    ax.bar(range(len(g)), g.sapma_A, color=[renk[e] for e in g.etiket], width=0.75)
    ax.set_xticks(range(len(g)))
    ax.set_xticklabels([t[8:10] + "." + t[5:7] for t in g.tarih], rotation=90, fontsize=6)
    ax.set_title(ad, fontsize=8)
    ax.axhline(0, color="#888888", lw=0.6)
axs[0].set_ylabel("Günlük sapma, Yöntem A (%)")
tr_eksen(axs[0])
from matplotlib.patches import Patch
ad_goster = {"resmi": "resmî tatil", "arife": "arife", "idari": "idari izin", "hafta sonu": "hafta sonu"}
fig.legend(handles=[Patch(color=c, label=ad_goster[k]) for k, c in renk.items()], loc="lower center", ncol=4, frameon=False, fontsize=7)
fig.tight_layout(rect=(0, 0.08, 1, 1))
kaydet(fig, "bayram")

# Şekil 3: (a) günlük profil biçimi, (b) 6 Şubat saatlik sapma
P = pd.read_csv(os.path.join(CIKTI, "profil.csv"), index_col=0)
s6 = np.array(R["deprem"]["6subat_saatlik_sapma_ref4pzt"])
fig, axs = plt.subplots(2, 1, figsize=(3.5, 4.1))
ax = axs[0]
for c, col, lab in (("normal_hafta_ici", C1, "Normal hafta içi"), ("normal_pazar", GRI, "Normal pazar"),
                    ("bayram_resmi", C2, "Bayram günleri")):
    ax.plot(P.index, P[c] * 100, color=col, lw=1.6, label=lab)
ax.set_xlabel("Saat")
ax.set_ylabel("Günlük toplam içindeki pay (%)")
tr_eksen(ax)
ax.set_xticks(range(0, 24, 3))
ax.legend(frameon=False, fontsize=7)
ax.set_title("(a) Saatlik pay profili", fontsize=8, loc="left")
ax = axs[1]
ax.bar(np.arange(24), s6, color=[GRI if h < 4 else C1 for h in range(24)], width=0.8)
ax.axhline(0, color="#888888", lw=0.6)
ax.axvline(3.5 + 17 / 60, color=KOYU, lw=0.8)
ax.axvline(13 + 24 / 60 - 0.5, color=KOYU, lw=0.8, ls=":")
ax.text(4.0, 3.2, "04.17", fontsize=7)
ax.text(13.3, 3.2, "13.24", fontsize=7)
ax.set_xlabel("Saat")
ax.set_ylabel("Sapma (%)")
tr_eksen(ax)
ax.set_xticks(range(0, 24, 3))
ax.set_title("(b) 6 Şubat 2023 saatlik sapma", fontsize=8, loc="left")
fig.tight_layout()
kaydet(fig, "profil_6subat")

# Şekil 5: tahmin (a) grup MAPE; (b) Ramazan 2024 çevresi
tab = pd.DataFrame(T["tablo"]).set_index("grup")
TP = pd.read_csv(os.path.join(CIKTI, "tahmin_2024.csv"), index_col=0, parse_dates=True)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw={"width_ratios": [1, 1.7]})
gr = ["normal", "ozel", "ozel_sonrasi", "tum"]
etk = ["Normal", "Özel", "Özel sonrası", "Tümü"]
x = np.arange(len(gr))
for i, (m, c, lab) in enumerate((("F0", GRI, "F0 haftalık naif"), ("F1", C1, "F1 özel gün bilgisiz"), ("F2", C2, "F2 özel gün bilgili"))):
    vals = tab.loc[gr, f"MAPE_{m}"].values
    ax[0].bar(x + (i - 1) * 0.27, vals, width=0.25, color=c, label=lab)
ax[0].set_xticks(x)
ax[0].set_xticklabels(etk, fontsize=7)
ax[0].set_ylabel("MAPE (%)")
tr_eksen(ax[0])
ax[0].legend(frameon=False, fontsize=6.5)
ax[0].set_title("(a) 2024 gün grupları", fontsize=8, loc="left")
w = TP.loc["2024-04-01":"2024-04-21"]
ax[1].plot(w.index, w.Tuketim, color=KOYU, lw=1.0, label="Gerçekleşen")
ax[1].plot(w.index, w.F1, color=C1, lw=0.9, label="F1")
ax[1].plot(w.index, w.F2, color=C2, lw=0.9, label="F2")
ax[1].axvspan(pd.Timestamp("2024-04-06"), pd.Timestamp("2024-04-15"), color=C2, alpha=0.1, lw=0)
ax[1].set_ylabel("Saatlik tüketim (MWh)")
tr_eksen(ax[1])
ax[1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d.%m"))
ax[1].legend(frameon=False, fontsize=6.5, ncol=3, loc="lower right", bbox_to_anchor=(1.0, 1.0), handlelength=1.2, columnspacing=0.8, borderaxespad=0.1)
ax[1].set_title("(b) Ramazan Bayramı 2024", fontsize=8, loc="left")
fig.tight_layout()
kaydet(fig, "tahmin")
print("Şekiller yazıldı:", sorted(os.listdir(SEK)))
