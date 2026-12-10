"""
Adım 3 - Transformer modellerinin eğitimi (GPU).

Kullanım (repo kök klasöründe):
  python scripts/03_transformer.py M5 qa --save        ana model, QA; demo için kaydedilir
  python scripts/03_transformer.py M6 qa               yalnız-yanıt ablasyonu
  python scripts/03_transformer.py M4 qa               BERT karşılaştırması
  python scripts/03_transformer.py M5_mnli qa          MNLI ön eğitimli başlangıç
  python scripts/03_transformer.py M5 qa --seed 43     tekrarlanabilirlik (farklı tohum)
  python scripts/03_transformer.py M5 dialogue         diğer görevler

Bellek yetmezse (CUDA out of memory):  --batch 8   (etkin batch yine 32 kalır)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse

from src import config
from src.transformer import train_eval

# Her deney: hangi hazır modelden başlanır, kaynak görülür mü?
EXPERIMENTS = {
    "M4": dict(model=config.BERT, answer_only=False),                # BERT-base çapraz kodlayıcı
    "M5": dict(model=config.DEBERTA, answer_only=False),             # DeBERTa-v3-base çapraz kodlayıcı (ANA MODEL)
    "M5_mnli": dict(model=config.DEBERTA_MNLI, answer_only=False),   # aynısı, MNLI ile ön eğitilmiş sürümden
    "M6": dict(model=config.DEBERTA, answer_only=True),              # yalnız yanıt: kaynak verilmez (ablasyon)
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=EXPERIMENTS)
    ap.add_argument("task", choices=config.TASKS)
    ap.add_argument("--seed", type=int, default=config.SEED)
    ap.add_argument("--batch", type=int, default=None, help="mikro batch (varsayılan config.MICRO_BATCH)")
    ap.add_argument("--save", action="store_true", help="eğitilmiş modeli models/ altına kaydet")
    a = ap.parse_args()

    exp = EXPERIMENTS[a.model]
    name = a.model if a.seed == config.SEED else f"{a.model}@s{a.seed}"
    train_eval(name, exp["model"], [a.task], [a.task], answer_only=exp["answer_only"], seed=a.seed,
               micro_batch=a.batch, save_as=f"{a.model}_{a.task}" if a.save else None)