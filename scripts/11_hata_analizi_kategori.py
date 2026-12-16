"""
Adım 11 - Hata analizi (G6): ekipçe elle doldurulan kategorileri işler.

Girdi
  results/hata_analizi_100.xlsx          ekibin doldurduğu Excel ('Hata_Analizi' sayfası, 'Kategori' sütunu)
  results/hata_analizi_100.csv           04_analiz.py'nin ürettiği 100 hatalı örnek (aynı sıra)

Çıktı (results/)
  hata_analizi_100.csv          manuel_kategori ve manuel_not sütunları doldurulmuş hali
  hata_analizi_kategori.csv     kategori x görev x hata türü (FN / FP) sayıları ve oranlar
  figures/sekil6_hata_kategorileri.png

GPU gerekmez, birkaç saniyede çalışır.
Çalıştırma:  python scripts/11_hata_analizi_kategori.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config

XLSX = config.RESULTS / "hata_analizi_100.xlsx"
CSV = config.RESULTS / "hata_analizi_100.csv"

CATS = {
    "A": "Varlık / ilişki değişimi",
    "B": "Kaynakta olmayan uydurma bilgi",
    "C": "Sayı / tarih hatası",
    "D": "Kaynak dışı ama gerçekte doğru bilgi",
    "E": "Sohbet / öznel ifade",
    "F": "Çok adımlı / dolaylı çıkarım",
    "G": "Biçim / üslup",
    "H": "Etiket gürültüsü / veri hatası",
}
TASK_TR = {"qa": "QA", "dialogue": "Diyalog", "summarization": "Özetleme"}

# ---------------------------------------------------------------- 1. Excel -> CSV
xl = pd.read_excel(XLSX, sheet_name="Hata_Analizi")
errs = pd.read_csv(CSV, encoding="utf-8-sig")
assert len(xl) == len(errs), f"satır sayısı uyuşmuyor: Excel {len(xl)}, CSV {len(errs)}"
# Excel, CSV'den aynı sırayla üretildi: sıranın bozulmadığını yanıt metniyle doğrula
same = (xl["Yanıt"].astype(str).str.strip().values == errs.answer.astype(str).str.strip().values)
assert same.all(), f"sıra bozulmuş, ilk uyuşmayan No: {int(xl['No'][~same].iloc[0])}"

cat_col = "Kategori" if "Kategori" in xl else "Manuel kategori"
code = xl[cat_col].fillna("").astype(str).str.strip().str[:1].str.upper()
errs["manuel_kategori"] = [f"{c} - {CATS[c]}" if c in CATS else "" for c in code]
errs["manuel_not"] = xl["Not"].fillna("").astype(str).str.strip().values
errs.to_csv(CSV, index=False, encoding="utf-8-sig")

empty = xl["No"][~code.isin(list(CATS))].tolist()
print(f"{len(errs) - len(empty)} / {len(errs)} satır etiketli -> {CSV.name}")
if empty:
    print(f"UYARI: boş ya da geçersiz kategori, No: {empty}")

# ---------------------------------------------------------------- 2. Özet tablo
lab = errs[errs.manuel_kategori != ""].copy()
lab["kod"] = lab.manuel_kategori.str[0]
lab["tur"] = lab.hata_turu.str[:2]                     # 'FN' / 'FP'
rows = []
for k, name in CATS.items():
    s = lab[lab.kod == k]
    row = {"kod": k, "kategori": name}
    for t in config.TASKS:
        if (lab.task == t).any():
            row[TASK_TR[t]] = int((s.task == t).sum())
    row.update(FN=int((s.tur == "FN").sum()), FP=int((s.tur == "FP").sum()), toplam=len(s),
               oran=round(len(s) / max(len(lab), 1), 3))
    rows.append(row)
tab = pd.DataFrame(rows)
tot = {"kod": "", "kategori": "TOPLAM", **{c: int(tab[c].sum()) for c in tab.columns if c not in ("kod", "kategori", "oran")},
       "oran": 1.0}
tab = pd.concat([tab, pd.DataFrame([tot])], ignore_index=True)
tab.to_csv(config.RESULTS / "hata_analizi_kategori.csv", index=False, encoding="utf-8-sig")
print("\n" + tab.to_string(index=False))

# README'ye yapıştırmak için Markdown tablo
cols = [c for c in tab.columns if c not in ("kod",)]
print("\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
for _, r in tab.iterrows():
    print("| " + " | ".join(f"{r[c]:.0%}" if c == "oran" else str(r[c]) for c in cols) + " |")

# ---------------------------------------------------------------- 3. Şekil
plot = tab[tab.kategori != "TOPLAM"].iloc[::-1]
fig, ax = plt.subplots(figsize=(8.5, 4.4))
y = range(len(plot))
ax.barh(y, plot.FN, color="#c0504d", label="FN – halüsinasyon kaçırıldı")
ax.barh(y, plot.FP, left=plot.FN, color="#4f81bd", label="FP – yanlış alarm")
for i, (fn, fp) in enumerate(zip(plot.FN, plot.FP)):
    if fn + fp:
        ax.text(fn + fp + 0.4, i, str(fn + fp), va="center", fontsize=9)
ax.set_yticks(list(y), [f"{k} – {n}" for k, n in zip(plot.kod, plot.kategori)], fontsize=9)
ax.set_xlabel("Hata sayısı (100 örneklem)")
ax.set_title("M5 hata analizi – elle atanan kategoriler", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=9, loc="lower right")
plt.tight_layout()
config.FIGURES.mkdir(parents=True, exist_ok=True)
plt.savefig(config.FIGURES / "sekil6_hata_kategorileri.png", dpi=200)
print("\nŞekil -> results/figures/sekil6_hata_kategorileri.png")
