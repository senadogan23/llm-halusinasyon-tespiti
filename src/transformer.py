"""
Transformer çapraz kodlayıcı / yalnız-yanıt modellerinin ince ayarı: M4, M5, M5-MNLI, M6.

Çapraz kodlayıcı (cross-encoder) girdisi:   [CLS] kaynak [SEP] yanıt [SEP]
  Kaynak ve yanıt AYNI dizide işlenir; öz-dikkat (self-attention) sayesinde yanıttaki her belirteç
  kaynaktaki her belirtece bakabilir -> "yanıttaki 1989, kaynaktaki 1844 ile çelişiyor" gibi ilişkiler öğrenilir.
  Dizi azami uzunluğu aşarsa YALNIZ KAYNAK kesilir (truncation="only_first"), yanıt hep korunur.
Yalnız-yanıt (M6) girdisi:                  [CLS] yanıt [SEP]          (kaynak hiç verilmez -> ablasyon)

Sınıflandırma: [CLS] temsilinin üzerine eklenen 2 çıkışlı doğrusal katman (yeni, rastgele başlatılır).
Kayıp: çapraz entropi. Optimizer: AdamW. Öğrenme oranı: %10 ısınma + doğrusal azalma.
Model seçimi: her epoch sonunda doğrulama F1; en iyi epoch'un ağırlıkları tutulur (erken durdurma).
"""
import gc
import json
import math
import shutil
import time

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          EarlyStoppingCallback, Trainer, TrainingArguments, set_seed)

from src import config
from src.data import load_split
from src.metrics import done, record

LABELS = {0: "destekleniyor", 1: "halusinasyon"}


def clip_words(text: str, n: int = config.ANSWER_MAX_WORDS) -> str:
    return " ".join(str(text).split()[:n])


def subsample(df: pd.DataFrame, n_rows, seed: int) -> pd.DataFrame:
    """Tabakalı alt örnekleme: örnek (ex_id) bazında seçilir ve her örneğin iki satırı (0 ve 1) birlikte
    alınır -> sınıflar tam dengeli kalır, aynı kaynağın eşi asla dışarıda kalmaz."""
    if n_rows is None or len(df) <= n_rows:
        return df
    ids = df.ex_id.drop_duplicates().sample(n_rows // 2, random_state=seed)
    return df[df.ex_id.isin(ids)]


def encode(df: pd.DataFrame, tok, max_len: int, answer_only: bool) -> Dataset:
    answers = [clip_words(a) for a in df.answer]
    if answer_only:
        enc = tok(answers, truncation=True, max_length=128)
    else:
        enc = tok(df.source.tolist(), answers, truncation="only_first", max_length=max_len)
    data = dict(enc)
    data["labels"] = df.label.astype(int).tolist()
    return Dataset.from_dict(data)


def _metrics(p):
    pred = p.predictions.argmax(-1)
    return {"f1": f1_score(p.label_ids, pred), "acc": accuracy_score(p.label_ids, pred)}


def load_model(model_name: str):
    """Önceden eğitilmiş modeli yükler ve 2 sınıflı yeni bir sınıflandırma başlığı ekler.
    MNLI modelinin 3 sınıflı başlığı (gerektirme/nötr/çelişki) atılıp yenisiyle değiştirilir."""
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=2, id2label=LABELS, label2id={v: k for k, v in LABELS.items()},
        ignore_mismatched_sizes=True)
    return tok, model.float()      # ağırlıklar fp32 tutulur; fp16 yalnızca ileri/geri hesapta (karma hassasiyet)


def train_eval(name: str, model_name: str, train_tasks: list, eval_tasks: list, answer_only: bool = False,
               seed: int = config.SEED, lr: float = config.LR, epochs: int = config.EPOCHS,
               max_len: int = None, micro_batch: int = None, caps: dict = None, save_as: str = None,
               _loader=load_model) -> dict:
    """Bir modeli eğitir, doğrulamada en iyi epoch'u seçer, test ve kontrollü testte değerlendirir.

    name        : sonuç tablosundaki ad (ör. "M5", "M6", "M5@s43")
    train_tasks : eğitimde kullanılan görevler (ör. ["qa"] ya da genelleme için ["qa", "summarization"])
    eval_tasks  : değerlendirilecek görevler; boş liste -> yalnız doğrulama F1 (ablasyon için)
    save_as     : verilirse eğitilmiş model models/<save_as> altına kaydedilir (demo için)
    """
    tag = f"{name}_{'+'.join(train_tasks)}"
    if eval_tasks and all(done(name, f"{t}_{k}") for t in eval_tasks for k in ("test", "ctrl")) \
            and (save_as is None or (config.MODELS / save_as).exists()):
        print(f"[atlandı] {tag} daha önce tamamlanmış (yeniden çalıştırmak için results/preds içindeki dosyalarını silin)")
        return {}
    f_sum = config.RESULTS / "egitim_ozeti.csv"
    if not eval_tasks and f_sum.exists() and tag in set(pd.read_csv(f_sum).tag):
        print(f"[atlandı] {tag} daha önce tamamlanmış (yalnız doğrulama deneyi)")
        return {}

    set_seed(seed)
    gc.collect(); torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    train_cap = {**config.TRAIN_CAP, **(caps or {})}
    train = pd.concat([subsample(load_split(t, "train"), train_cap[t], seed) for t in train_tasks])
    train = train.sample(frac=1, random_state=seed).reset_index(drop=True)          # görevleri karıştır
    val = pd.concat([subsample(load_split(t, "val"), config.VAL_CAP[t], seed) for t in train_tasks]).reset_index(drop=True)
    L = max_len or max(config.MAX_LEN[t] for t in train_tasks)
    bs = micro_batch or min(config.MICRO_BATCH[t] for t in train_tasks)
    accum = config.EFFECTIVE_BATCH // bs

    print(f"\n== {tag} | {model_name} | eğitim={len(train)} doğrulama={len(val)} | yalnız-yanıt={answer_only} "
          f"| max_len={L} | batch={bs}x{accum}={bs * accum} | lr={lr} | tohum={seed}")

    tok, model = _loader(model_name)
    ds_train, ds_val = encode(train, tok, L, answer_only), encode(val, tok, L, answer_only)

    steps = math.ceil(len(train) / (bs * accum)) * epochs
    ckpt_dir = config.MODELS / f"_ckpt_{tag}"            # geçici; eğitim bitince silinir
    args = TrainingArguments(
        output_dir=str(ckpt_dir),
        eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="f1", greater_is_better=True,
        save_total_limit=1, save_only_model=True,
        learning_rate=lr, weight_decay=config.WEIGHT_DECAY,
        warmup_steps=int(config.WARMUP_RATIO * steps), lr_scheduler_type="linear", optim="adamw_torch",
        per_device_train_batch_size=bs, per_device_eval_batch_size=bs * 2, gradient_accumulation_steps=accum,
        num_train_epochs=epochs, fp16=config.FP16 and torch.cuda.is_available(),
        logging_steps=50, report_to="none", seed=seed, dataloader_num_workers=0,
    )
    trainer = Trainer(model=model, args=args, train_dataset=ds_train, eval_dataset=ds_val,
                      data_collator=DataCollatorWithPadding(tok), processing_class=tok, compute_metrics=_metrics,
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=config.EARLY_STOP_PATIENCE)])
    trainer.train()

    # Eğitim günlüğü (kayıp / doğrulama F1 eğrileri için)
    config.RESULTS.mkdir(parents=True, exist_ok=True)
    (config.RESULTS / "logs").mkdir(exist_ok=True)
    hist = pd.DataFrame(trainer.state.log_history)
    hist.to_csv(config.RESULTS / "logs" / f"{tag}.csv", index=False)
    ev_hist = hist.dropna(subset=["eval_f1"]) if "eval_f1" in hist else pd.DataFrame()
    if len(ev_hist):
        print(ev_hist[["epoch", "eval_loss", "eval_f1", "eval_acc"]].to_string(index=False))

    best_val = float(trainer.state.best_metric)
    best_epoch = float(ev_hist.loc[ev_hist.eval_f1.idxmax(), "epoch"]) if len(ev_hist) else float("nan")

    # Test ve uzunluk-kontrollü test
    for t in eval_tasks:
        for kind in ("test", "ctrl"):
            ev = load_split(t, kind)
            logits = trainer.predict(encode(ev, tok, min(config.MAX_LEN[t], L), answer_only)).predictions
            prob = softmax(logits.astype(np.float64), axis=-1)[:, 1]
            record(name, f"{t}_{kind}", ev, (prob >= 0.5).astype(int), prob, seed=seed)

    if save_as:
        out = config.MODELS / save_as
        trainer.save_model(str(out)); tok.save_pretrained(str(out))
        json.dump(dict(name=name, base_model=model_name, train_tasks=train_tasks, answer_only=answer_only,
                       max_len=L, best_val_f1=best_val), open(out / "proje_bilgisi.json", "w"), indent=1)
        print("Model kaydedildi:", out)

    minutes = (time.time() - t0) / 60
    peak_gb = torch.cuda.max_memory_allocated() / 1024 ** 3 if torch.cuda.is_available() else 0.0
    summary = dict(tag=tag, name=name, base_model=model_name, train_tasks="+".join(train_tasks),
                   answer_only=answer_only, seed=seed, lr=lr, max_len=L, batch=f"{bs}x{accum}",
                   n_train=len(train), n_val=len(val), epochs_run=float(hist.epoch.max()),
                   best_epoch=best_epoch, best_val_f1=best_val, minutes=round(minutes, 1), peak_gpu_gb=round(peak_gb, 2))
    f = config.RESULTS / "egitim_ozeti.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame([summary])]).drop_duplicates("tag", keep="last").to_csv(f, index=False)
    print(f"en iyi doğrulama F1={best_val:.4f} (epoch {best_epoch}) | süre {minutes:.1f} dk | en yüksek GPU bellek {peak_gb:.2f} GB")

    shutil.rmtree(ckpt_dir, ignore_errors=True)
    del trainer, model
    gc.collect(); torch.cuda.empty_cache()
    return summary
