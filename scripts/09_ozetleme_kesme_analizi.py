"""
Adım 9 - Özetleme analizi: M5 ile M6 neden eşit çıkıyor? Sebep 512 belirteç kesmesi mi?
Yeniden eğitim YAPMAZ; results/preds/ altındaki M5 ve M6 tahminlerini ve HaluEval belgesini kullanır.
GPU gerekmez, birkaç saniyede çalışır.

Çalıştırma:  python scripts/09_ozetleme_kesme_analizi.py

Mantık
  Özetleme belgeleri uzun (medyan ~600 kelime). Transformer en fazla 512 belirteç alıyor ve
  yalnız kaynak kesiliyor. Eğer M5'in M6'yı geçememesinin sebebi kesme ise, belgenin TAMAMININ
  modele sığdığı kısa belgelerde M5 > M6 olmalı. Olmuyorsa sebep kesme değil, halüsinasyonlu
  özetlerin kaynağa bakmadan da tanınabilecek izler taşımasıdır.

Üretilenler (results/)
  ozetleme_kesme_analizi.csv   belge uzunluğu dilimlerine göre M5 ve M6 doğruluğu + McNemar
  ozetleme_m5_m6_uyum.csv      M5 ile M6 tahminlerinin ne kadar örtüştüğü
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from src import config
from src.data import download, word_count

TASK = "summarization"
# Kelime dilimleri. DeBERTa-v3 İngilizce haberde kelime başına ~1,3 belirteç üretir; özet de aynı
# girdiye eklendiği için (~50-70 kelime) 250 kelimeye kadar olan belgeler 512 belirtece kesinlikle sığar.
BINS = [0, 250, 350, 450, 600, 800, 10_000]
LABELS = ["0-250 (tamamı sığıyor)", "251-350", "351-450", "451-600", "601-800", "800+"]

raw = download(TASK)
doc_words = {i: word_count(r["document"]) for i, r in enumerate(raw)}


def load(model: str, ev: str) -> pd.DataFrame:
    return pd.read_csv(config.RESULTS / "preds" / f"{model}__{TASK}_{ev}.csv")


def compare(g: pd.DataFrame) -> dict:
    c5, c6 = g.pred5 == g.label, g.pred6 == g.label
    b, c = int((c5 & ~c6).sum()), int((~c5 & c6).sum())
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return dict(ornek=len(g), M5_dogruluk=round(c5.mean(), 4), M6_dogruluk=round(c6.mean(), 4),
                M5_dogru_M6_yanlis=b, M5_yanlis_M6_dogru=c, p=round(p, 4), anlamli=p < 0.05)


rows, agree = [], []
for ev in ["test", "ctrl"]:
    m5, m6 = load("M5", ev), load("M6", ev)
    assert (m5.ex_id.values == m6.ex_id.values).all() and (m5.label.values == m6.label.values).all()
    d = pd.DataFrame(dict(ex_id=m5.ex_id, label=m5.label, pred5=m5.pred, pred6=m6.pred,
                          score5=m5.score, score6=m6.score))
    d["belge_kelime"] = d.ex_id.map(doc_words)
    d["dilim"] = pd.cut(d.belge_kelime, BINS, labels=LABELS)

    for name, g in d.groupby("dilim", observed=True):
        rows.append(dict(kume=ev, belge_uzunlugu=name, **compare(g)))
    rows.append(dict(kume=ev, belge_uzunlugu="TÜMÜ", **compare(d)))

    agree.append(dict(kume=ev, ornek=len(d),
                      ayni_tahmin_orani=round((d.pred5 == d.pred6).mean(), 4),
                      skor_korelasyonu=round(np.corrcoef(d.score5, d.score6)[0, 1], 4)))

out = pd.DataFrame(rows)
out.to_csv(config.RESULTS / "ozetleme_kesme_analizi.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(agree).to_csv(config.RESULTS / "ozetleme_m5_m6_uyum.csv", index=False, encoding="utf-8-sig")

print(out.to_string(index=False))
print()
print(pd.DataFrame(agree).to_string(index=False))
med = np.median(list(doc_words.values()))
print(f"\nBelge uzunluğu medyanı: {med:.0f} kelime; 250 kelimeden kısa belge oranı: "
      f"{np.mean([v <= 250 for v in doc_words.values()]):.1%}")
