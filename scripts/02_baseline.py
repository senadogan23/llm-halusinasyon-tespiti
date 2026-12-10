"""
Adım 2 - Referans (baseline) modeller: M0 ve M1.

  M0  : Uzunluk eşiği. Yanıt kelime sayısı > eşik ise "halüsinasyon".
        Eşik yalnızca EĞİTİM kümesinde, doğruluğu en yüksek yapan değer olarak seçilir.
        Amacı: kaynak metni hiç okumadan, sadece yüzeysel ipucuyla ne kadar başarı alınabildiğini ölçmek.
  M1a : TF-IDF (1-2 gram) + Lojistik Regresyon, YALNIZ yanıt metni.   -> kaynağı görmeyen klasik model
  M1b : TF-IDF (1-2 gram) + Lojistik Regresyon, kaynak + yanıt.        -> kaynağı gören klasik model
        TF-IDF sözlüğü yalnızca eğitim kümesinden öğrenilir (veri sızıntısı önlemi).

Çalıştırma:  python scripts/02_baseline.py      (CPU, ~1-2 dk)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src import config
from src.data import load_split
from src.metrics import record, results_table

thresholds = {}

for task in config.TASKS:
    print(f"\n=== {task} ===")
    train = load_split(task, "train")

    # --- M0: uzunluk eşiği (eğitim kümesinde en yüksek doğruluğu veren eşik) ---
    candidates = np.sort(train.alen.unique())
    accs = [((train.alen > c).astype(int) == train.label).mean() for c in candidates]
    thr = int(candidates[int(np.argmax(accs))])
    thresholds[task] = thr
    print(f"M0 eşiği: yanıt > {thr} kelime ise halüsinasyon (eğitim doğruluğu {max(accs):.4f})")

    # --- M1a: yalnız yanıt ---
    vec_a = TfidfVectorizer(**config.TFIDF).fit(train.answer)
    clf_a = LogisticRegression(max_iter=1000, random_state=config.SEED).fit(vec_a.transform(train.answer), train.label)

    # --- M1b: kaynak + yanıt (tek metin olarak birleştirilir) ---
    joint = lambda d: d.source + " " + d.answer
    vec_b = TfidfVectorizer(**config.TFIDF).fit(joint(train))
    clf_b = LogisticRegression(max_iter=1000, random_state=config.SEED).fit(vec_b.transform(joint(train)), train.label)

    for kind in ("test", "ctrl"):
        ev, name = load_split(task, kind), f"{task}_{kind}"
        record("M0", name, ev, (ev.alen > thr).astype(int), ev.alen)
        pa = clf_a.predict_proba(vec_a.transform(ev.answer))[:, 1]
        record("M1a", name, ev, (pa >= 0.5).astype(int), pa)
        pb = clf_b.predict_proba(vec_b.transform(joint(ev)))[:, 1]
        record("M1b", name, ev, (pb >= 0.5).astype(int), pb)

json.dump(thresholds, open(config.RESULTS / "m0_esikler.json", "w"), indent=1)
print("\n=== F1 özeti (test = genel test, ctrl = uzunluk-kontrollü test) ===")
print(results_table("f1").to_string())