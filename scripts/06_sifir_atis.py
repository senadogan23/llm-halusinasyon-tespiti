"""
Adım 6 - Sıfır-atış (zero-shot) NLI referansı: MNLI ile eğitilmiş DeBERTa-v3-base, HİÇ İNCE AYAR YAPILMADAN.

Doğal dil çıkarımı (NLI): "öncül" (premise) verildiğinde "hipotez" doğru mu (gerektirme), yanlış mı (çelişki),
belirsiz mi (nötr)? Kaynak tutarlılığı bu soruya çok benzer: kaynak = öncül, yanıt = hipotez.
  QA      : öncül = bilgi paragrafı,              hipotez = soru + yanıt   ("yes" gibi yanıtlar sorusuz anlamsız)
  Diyalog : öncül = bilgi + diyalog geçmişi,      hipotez = yanıt
  Özetleme: öncül = belge,                         hipotez = özet
Halüsinasyon skoru = 1 - P(gerektirme) = P(nötr) + P(çelişki).
Karar eşiği yalnız DOĞRULAMA kümesinde, F1'i en yüksek yapan değer olarak seçilir; test kümesine dokunulmaz.

Amaç: önceden eğitilmiş bir NLI modelinin bu probleme ince ayarsız ne kadar uyduğunu görmek ve
ince ayarın (M5 / M5_mnli) katkısını ölçmek.

Kullanım:  python scripts/06_sifir_atis.py            (üç görev)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json

import numpy as np
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src import config
from src.data import load_split
from src.metrics import done, record
from src.transformer import clip_words, subsample

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def premise_hypothesis(df, task):
    if task == "qa":
        parts = df.source.str.split(" [SEP] ", n=1, regex=False)
        question, knowledge = parts.str[0], parts.str[1]
        return knowledge.tolist(), [f"{q} {clip_words(a)}" for q, a in zip(question, df.answer)]
    premise = df.source.str.replace(" [SEP] ", " ", regex=False).tolist()
    return premise, [clip_words(a) for a in df.answer]


@torch.no_grad()
def nli_scores(tok, model, ent_id, premises, hyps, max_len, bs=16):
    out = []
    for i in range(0, len(premises), bs):
        enc = tok(premises[i:i + bs], hyps[i:i + bs], truncation="only_first", max_length=max_len,
                  padding=True, return_tensors="pt").to(DEVICE)
        with torch.autocast("cuda", enabled=DEVICE == "cuda"):
            logits = model(**enc).logits
        out.append(1 - torch.softmax(logits.float(), -1)[:, ent_id].cpu().numpy())
    return np.concatenate(out)


def run(task, tok, model, ent_id):
    if done("M5_zeroshot", f"{task}_ctrl"):
        print(f"[atlandı] sıfır-atış {task}"); return
    val = subsample(load_split(task, "val"), config.VAL_CAP[task], config.SEED)
    sv = nli_scores(tok, model, ent_id, *premise_hypothesis(val, task), config.MAX_LEN[task])
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    f1s = [f1_score(val.label, (sv >= g).astype(int)) for g in grid]
    thr = float(grid[int(np.argmax(f1s))])
    print(f"[{task}] doğrulamada seçilen eşik {thr:.2f} (doğrulama F1 {max(f1s):.4f})")
    for kind in ("test", "ctrl"):
        ev = load_split(task, kind)
        p = nli_scores(tok, model, ent_id, *premise_hypothesis(ev, task), config.MAX_LEN[task])
        record("M5_zeroshot", f"{task}_{kind}", ev, (p >= thr).astype(int), p, threshold=thr)
    f = config.RESULTS / "sifir_atis_esikler.json"
    d = json.load(open(f)) if f.exists() else {}
    d[task] = dict(esik=thr, dogrulama_f1=max(f1s))
    json.dump(d, open(f, "w"), indent=1)


if __name__ == "__main__":
    tok = AutoTokenizer.from_pretrained(config.DEBERTA_MNLI)
    model = AutoModelForSequenceClassification.from_pretrained(config.DEBERTA_MNLI).float().to(DEVICE).eval()
    ent_id = [i for i, l in model.config.id2label.items() if "entail" in l.lower()][0]
    print("Etiketler:", model.config.id2label, "| gerektirme sınıfı:", ent_id)
    for t in (sys.argv[1:] or config.TASKS):
        run(t, tok, model, ent_id)
