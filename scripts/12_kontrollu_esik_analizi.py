"""
Adım 12 - Uzunluk-kontrollü kümenin eşik duyarlılığı.

Soru: Kontrollü kümede neden "uzunluk farkı en fazla 3 kelime" (config.CTRL_MAX_DIFF) kullanıldı?
Farklı eşiklerde (0, 1, 2, 3, 4, 5, 7, 10 kelime ve sınırsız) test kümesinden kaç çift kaldığını ve
uzunluk ipucunun ne kadar işe yaradığını ölçer:

  - M0 (uzunluk eşiği) F1 ve ROC-AUC: uzunluk ipucunun gücü. ROC-AUC 0,5'e yakınsa ipucu kalmamıştır.
  - M5 ve M6 F1: aynı alt kümede ana model ve yalnız-yanıt modeli.

Yeni eğitim yapılmaz. Kayıtlı test tahminleri (results/preds/M5__<görev>_test.csv vb.) ve
M0 eşikleri (results/m0_esikler.json) kullanılır. GPU gerekmez, birkaç saniyede çalışır.

Çıktı: results/kontrollu_esik_analizi.csv
Çalıştırma: python scripts/12_kontrollu_esik_analizi.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from src import config
from src.data import load_split

ESIKLER = [0, 1, 2, 3, 4, 5, 7, 10, None]          # None = sınırsız (tüm test kümesi)
m0_esik = json.load(open(config.RESULTS / "m0_esikler.json"))


def preds(model: str, task: str) -> pd.DataFrame:
    p = pd.read_csv(config.RESULTS / "preds" / f"{model}__{task}_test.csv")
    return p[["ex_id", "label", "pred"]].rename(columns={"pred": f"pred_{model}"})


rows = []
for task in config.TASKS:
    test = load_split(task, "test")[["ex_id", "label", "alen"]]
    for m in ("M5", "M6"):
        test = test.merge(preds(m, task), on=["ex_id", "label"], how="left")
    assert test.pred_M5.notna().all() and test.pred_M6.notna().all(), "tahmin dosyası test kümesiyle eşleşmiyor"

    piv = test.pivot_table(index="ex_id", columns="label", values="alen", aggfunc="first").dropna()
    fark = (piv[1] - piv[0]).abs()
    for d in ESIKLER:
        keep = fark.index if d is None else fark.index[fark <= d]
        sub = test[test.ex_id.isin(keep)]
        if sub.label.nunique() < 2:
            continue
        m0 = (sub.alen > m0_esik[task]).astype(int)
        rows.append(dict(
            gorev=task,
            esik="sınırsız" if d is None else f"<= {d}",
            cift=len(keep),
            test_payi=round(len(keep) / len(fark), 3),
            ort_uzunluk_farki=round(float(fark.loc[keep].mean()), 2),
            M0_f1=round(f1_score(sub.label, m0, zero_division=0), 3),
            M0_roc_auc=round(roc_auc_score(sub.label, sub.alen), 3),
            M5_f1=round(f1_score(sub.label, sub.pred_M5), 3),
            M6_f1=round(f1_score(sub.label, sub.pred_M6), 3),
        ))

out = pd.DataFrame(rows)
out.to_csv(config.RESULTS / "kontrollu_esik_analizi.csv", index=False, encoding="utf-8-sig")
for task, g in out.groupby("gorev", sort=False):
    print(f"\n=== {task} ===")
    print(g.drop(columns="gorev").to_string(index=False))
print("\n-> results/kontrollu_esik_analizi.csv")
print(f"Projede kullanılan eşik: <= {config.CTRL_MAX_DIFF} kelime (src/config.py, CTRL_MAX_DIFF).")
