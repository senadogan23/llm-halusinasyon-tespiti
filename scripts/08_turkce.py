"""
Adım 8 - Türkçe deney: çeviri tabanlı Türkçe girdi desteği ve değerlendirmesi.

Soru: "Sistem Türkçe bir kaynak ve Türkçe bir yanıtla kullanılırsa ne kadar başarılı olur?"
Türkçe etiketli bir halüsinasyon veri seti olmadığı için QA test kümesinin bir bölümü makine çevirisiyle
Türkçeye çevrilir ve şu iş akışı ölçülür:

  Türkçe kaynak + Türkçe soru + Türkçe yanıt
      -> TR->EN makine çevirisi (opus-mt-tc-big-tr-en)
      -> M5 (İngilizce HaluEval ile eğitilmiş DeBERTa-v3 çapraz kodlayıcı)
      -> halüsinasyon olasılığı

Kümeler: QA genel testinden rastgele 300 örnek (600 satır) + QA uzunluk-kontrollü testinin tamamı (224 örnek, 448 satır).
Karşılaştırma: aynı örneklerde M5'in orijinal İngilizce sonucu.
Sınırlılık: Türkçe metinler insan tarafından değil makine çevirisiyle üretilmiştir; çeviri hataları etiketi
değiştirebilir (ör. bir sayı ya da isim çeviride bozulursa). Sonuçlar bu çekinceyle yorumlanmalıdır.

Çalıştırma:  python scripts/08_turkce.py            (önce M5 qa --save ile eğitilmiş olmalı)
Üretilenler: results/turkce/qa_turkce.csv (İngilizce, Türkçe ve geri çeviri metinleri), results/turkce_sonuclar.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
from scipy.special import softmax
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src import config
from src.data import load_split
from src.metrics import compute, load_preds
from src.transformer import clip_words
from src.translate import EN_TR, TR_EN, Translator

OUT_DIR = config.RESULTS / "turkce"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_subset():
    test, ctrl = load_split("qa", "test"), load_split("qa", "ctrl")
    ids = test.ex_id.drop_duplicates().sample(300, random_state=config.SEED)
    sub = pd.concat([test[test.ex_id.isin(ids)].assign(kume="genel_test_300"), ctrl.assign(kume="kontrollu_test")])
    parts = sub.source.str.split(" [SEP] ", n=1, regex=False)
    return sub.assign(question_en=parts.str[0], knowledge_en=parts.str[1], answer_en=sub.answer).reset_index(drop=True)


def translate_columns(df, tr, cols_in, cols_out):
    for ci, co in zip(cols_in, cols_out):
        uniq = list(dict.fromkeys(df[ci]))
        mapping = dict(zip(uniq, tr(uniq)))
        df[co] = df[ci].map(mapping)
        print(f"  {ci} -> {co}: {len(uniq)} benzersiz metin")
    return df


@torch.no_grad()
def m5_probs(df, qcol, kcol, acol, model_dir):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).float().to(DEVICE).eval()
    src = [f"{q} [SEP] {k}" for q, k in zip(df[qcol], df[kcol])]
    ans = [clip_words(a) for a in df[acol]]
    out = []
    for i in range(0, len(df), 32):
        enc = tok(src[i:i + 32], ans[i:i + 32], truncation="only_first", max_length=config.MAX_LEN["qa"],
                  padding=True, return_tensors="pt").to(DEVICE)
        out.append(softmax(model(**enc).logits.float().cpu().numpy().astype(np.float64), axis=-1)[:, 1])
    del model; torch.cuda.empty_cache()
    return np.concatenate(out)


if __name__ == "__main__":
    model_dir = config.MODELS / "M5_qa"
    if not model_dir.exists():
        raise SystemExit("Önce: python scripts/03_transformer.py M5 qa --save")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    f_csv = OUT_DIR / "qa_turkce.csv"

    if f_csv.exists():
        df = pd.read_csv(f_csv)
        print("Var olan çeviriler kullanılıyor:", f_csv)
    else:
        df = build_subset()
        print(f"Türkçe alt küme: {df.ex_id.nunique()} örnek, {len(df)} satır")
        print("EN -> TR çeviri ...")
        en_tr = Translator(EN_TR)
        df = translate_columns(df, en_tr, ["question_en", "knowledge_en", "answer_en"], ["question_tr", "knowledge_tr", "answer_tr"])
        del en_tr; torch.cuda.empty_cache()
        print("TR -> EN geri çeviri (sistemin Türkçe girdiyi işleme biçimi) ...")
        tr_en = Translator(TR_EN)
        df = translate_columns(df, tr_en, ["question_tr", "knowledge_tr", "answer_tr"], ["question_bt", "knowledge_bt", "answer_bt"])
        del tr_en; torch.cuda.empty_cache()
        df[["kume", "ex_id", "label", "question_en", "knowledge_en", "answer_en", "question_tr", "knowledge_tr",
            "answer_tr", "question_bt", "knowledge_bt", "answer_bt"]].to_csv(f_csv, index=False, encoding="utf-8-sig")

    # Türkçe girdi (TR -> EN) ile M5
    p_tr = m5_probs(df, "question_bt", "knowledge_bt", "answer_bt", model_dir)
    df["prob_turkce"] = p_tr

    rows = []
    for kume, en_eval in [("genel_test_300", "qa_test"), ("kontrollu_test", "qa_ctrl")]:
        d = df[df.kume == kume]
        en = load_preds("M5", en_eval).merge(d[["ex_id", "label"]], on=["ex_id", "label"])     # aynı örnekler, İngilizce sonuç
        m_en = compute(en.label, en.pred, en.score)
        m_tr = compute(d.label, (d.prob_turkce >= 0.5).astype(int), d.prob_turkce)
        for k in ("f1", "acc", "roc_auc"):
            rows.append(dict(kume=kume, n=len(d), metrik=k, ingilizce_orijinal=round(m_en[k], 4),
                             turkce_ceviri_ile=round(m_tr[k], 4), fark=round(m_tr[k] - m_en[k], 4)))
        # Örnek bazında karar değişimi
        merged = d.merge(en[["ex_id", "label", "pred"]], on=["ex_id", "label"])
        changed = int(((merged.prob_turkce >= 0.5).astype(int) != merged.pred).sum())
        print(f"[{kume}] Türkçe girdide kararı değişen satır: {changed} / {len(merged)}")

    res = pd.DataFrame(rows)
    res.to_csv(config.RESULTS / "turkce_sonuclar.csv", index=False)
    df.to_csv(f_csv, index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print("\n=== Türkçe girdi (makine çevirisi -> M5) vs orijinal İngilizce ===")
    print(res.to_string(index=False))
    print("\nÖrnek (ilk satır):")
    r = df.iloc[0]
    print("SORU   :", r.question_tr); print("KAYNAK :", str(r.knowledge_tr)[:300]); print("YANIT  :", r.answer_tr,
          "| etiket:", r.label, "| halüsinasyon olasılığı:", round(r.prob_turkce, 3))
