"""
Adım 1 - Veri hazırlama ve inceleme.

Çalıştırma (repo kök klasöründe):  python scripts/01_veri_hazirla.py

Üretilen dosyalar
  data/processed/{görev}_{train,val,test,ctrl}.parquet   işlenmiş veri (git'e gitmez)
  results/veri_temizleme.csv                            temizleme istatistikleri
  results/veri_boyutlari.csv                            küme boyutları
  results/tablo1_veri.csv                               uzunluk analizi (Tablo 1)
  results/figures/sekil1_uzunluk.png                    yanıt uzunluğu dağılımları (Şekil 1)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # "from src import ..." için

import matplotlib
matplotlib.use("Agg")                                               # pencere açmadan dosyaya çiz
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.data import build_pairs, controlled_subset, save_split, split_task, word_count

config.RESULTS.mkdir(parents=True, exist_ok=True)
config.FIGURES.mkdir(parents=True, exist_ok=True)

clean_stats, sizes, eda, alldata = [], [], [], {}

for task in config.TASKS:
    df, st = build_pairs(task)
    train, val, test = split_task(df)
    ctrl = controlled_subset(test)
    save_split(task, dict(train=train, val=val, test=test, ctrl=ctrl))
    clean_stats.append(st)
    alldata[task] = df

    sizes.append({
        "görev": task,
        "eğitim": len(train), "doğrulama": len(val), "test": len(test),
        "kontrollü test (satır)": len(ctrl), "kontrollü test (örnek çifti)": len(ctrl) // 2,
        "eğitim halüs. oranı": round(train.label.mean(), 3),
        "test halüs. oranı": round(test.label.mean(), 3),
        "eğitim kaynak grubu": train.group.nunique(),
        "doğrulama kaynak grubu": val.group.nunique(),
        "test kaynak grubu": test.group.nunique(),
    })

    pair = df.pivot_table(index="ex_id", columns="label", values="alen", aggfunc="first").dropna()
    eda.append({
        "görev": task,
        "doğru yanıt ort. (kelime)": round(df[df.label == 0].alen.mean(), 1),
        "halüs. yanıt ort. (kelime)": round(df[df.label == 1].alen.mean(), 1),
        "doğru yanıt medyan": df[df.label == 0].alen.median(),
        "halüs. yanıt medyan": df[df.label == 1].alen.median(),
        "halüs. daha uzun olan örnek oranı": round((pair[1] > pair[0]).mean(), 3),
        "kaynak ort. (kelime)": round(df.drop_duplicates("ex_id").source.map(word_count).mean()),
        "kaynak en fazla (kelime)": df.drop_duplicates("ex_id").source.map(word_count).max(),
        "benzersiz kaynak grubu": df.group.nunique(),
    })

clean_df, size_df, eda_df = pd.DataFrame(clean_stats), pd.DataFrame(sizes), pd.DataFrame(eda)
clean_df.to_csv(config.RESULTS / "veri_temizleme.csv", index=False)
size_df.to_csv(config.RESULTS / "veri_boyutlari.csv", index=False)
eda_df.to_csv(config.RESULTS / "tablo1_veri.csv", index=False)

pd.set_option("display.width", 200, "display.max_columns", 20)
print("\n=== Temizleme ===");          print(clean_df.to_string(index=False))
print("\n=== Küme boyutları ===");     print(size_df.to_string(index=False))
print("\n=== Uzunluk analizi (Tablo 1) ==="); print(eda_df.to_string(index=False))
print("\nToplam temiz çift:", int(clean_df.temiz_satir.sum()))
print("Sızıntı kontrolü: tüm görevlerde kümeler arası ortak kaynak / örnek = 0 (assert geçti)")

# Şekil 1: görev ve etikete göre yanıt uzunluğu dağılımı
names = {"qa": "Soru yanıtlama", "dialogue": "Diyalog", "summarization": "Özetleme"}
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for ax, task in zip(axes, config.TASKS):
    d = alldata[task]
    hi = d.alen.quantile(0.99)
    bins = np.linspace(0, hi, 40)
    ax.hist(d[d.label == 0].alen.clip(upper=hi), bins=bins, alpha=0.6, label="Desteklenen (0)")
    ax.hist(d[d.label == 1].alen.clip(upper=hi), bins=bins, alpha=0.6, label="Halüsinasyon (1)")
    ax.set_title(names[task]); ax.set_xlabel("Yanıt uzunluğu (kelime, %99'da kırpıldı)"); ax.set_ylabel("Örnek sayısı")
axes[0].legend()
plt.tight_layout()
plt.savefig(config.FIGURES / "sekil1_uzunluk.png", dpi=200)
print("Şekil kaydedildi:", config.FIGURES / "sekil1_uzunluk.png")