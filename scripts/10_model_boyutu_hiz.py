"""
Adım 10 - Model boyutu ve tahmin hızı.
Yeniden eğitim YAPMAZ. models/ altındaki kayıtlı Transformer modellerini yükler, parametre sayısını
sayar ve tek örnek için tahmin süresini ölçer. Bilgisayarda hangi modeller varsa onları ölçer.
GPU varsa GPU'da, yoksa CPU'da ölçer (hangisi kullanıldığı tabloya yazılır).

Çalıştırma:  python scripts/10_model_boyutu_hiz.py

Üretilen:  results/model_boyutu_hiz.csv
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src import config

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_WARMUP, N_RUNS = 3, 20

# Ölçüm için sabit bir QA örneği (HaluEval QA'dan, demodaki örnekle aynı türde)
SOURCE = ("Which magazine was started first Arthur's Magazine or First for Women? [SEP] "
          "Arthur's Magazine (1844-1846) was an American literary periodical published in Philadelphia "
          "in the 19th century. First for Women is a woman's magazine published by Bauer Media Group in the USA. "
          "The magazine was started in 1989.")
ANSWER = "First for Women was started first."

rows = []
for d in sorted(config.MODELS.iterdir()) if config.MODELS.exists() else []:
    info_path = d / "proje_bilgisi.json"
    if not info_path.exists():
        continue
    info = json.load(open(info_path, encoding="utf-8"))
    print(f"Ölçülüyor: {d.name} ...")
    tok = AutoTokenizer.from_pretrained(d)
    model = AutoModelForSequenceClassification.from_pretrained(d).float().to(DEVICE).eval()
    n_params = sum(p.numel() for p in model.parameters())
    size_mb = sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1024 ** 2

    if info.get("answer_only"):
        enc = tok(ANSWER, truncation=True, max_length=128, return_tensors="pt")
    else:
        enc = tok(SOURCE, ANSWER, truncation="only_first", max_length=info.get("max_len", 256), return_tensors="pt")
    enc = enc.to(DEVICE)

    with torch.no_grad():
        for _ in range(N_WARMUP):
            model(**enc)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(N_RUNS):
            model(**enc)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / N_RUNS * 1000

    rows.append(dict(model=d.name, parametre_milyon=round(n_params / 1e6, 1), disk_mb=round(size_mb),
                     girdi_belirtec=int(enc["input_ids"].shape[1]), cihaz=DEVICE.type,
                     ornek_basina_ms=round(ms, 1)))
    del model
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()

if not rows:
    sys.exit("models/ klasöründe kayıtlı model bulunamadı (proje_bilgisi.json olan klasörler aranır).")

out = pd.DataFrame(rows)
out.to_csv(config.RESULTS / "model_boyutu_hiz.csv", index=False, encoding="utf-8-sig")
print()
print(out.to_string(index=False))
