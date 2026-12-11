"""
Değerlendirme: metrik hesaplama, sonuçların ve tahminlerin kaydı, McNemar testi.

Pozitif sınıf = halüsinasyon (1).
  Precision : "halüsinasyon" dediklerimizin ne kadarı gerçekten halüsinasyon  (yanlış alarm ölçüsü)
  Recall    : gerçek halüsinasyonların ne kadarını yakaladık                  (kaçırma ölçüsü)
  F1        : Precision ve Recall'un harmonik ortalaması
  ROC-AUC   : eşikten bağımsız ayırt edicilik (0,5 = yazı tura, 1 = mükemmel)
  PR-AUC    : eşikten bağımsız; halüsinasyonun azınlık olduğu gerçek kullanımda daha bilgilendirici

Her sonuç anında diske yazılır:
  results/sonuclar.csv                 tüm modellerin tüm metrikleri (model x değerlendirme kümesi)
  results/preds/{model}__{kume}.csv    örnek bazında tahminler (McNemar ve hata analizi için)
"""
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, average_precision_score, precision_recall_fscore_support,
                             roc_auc_score)

from src import config

RESULTS_CSV = config.RESULTS / "sonuclar.csv"
PREDS_DIR = config.RESULTS / "preds"


def compute(y, yhat, score) -> dict:
    y, yhat, score = np.asarray(y), np.asarray(yhat), np.asarray(score, dtype=float)
    p, r, f, _ = precision_recall_fscore_support(y, yhat, average="binary", zero_division=0)
    return dict(acc=accuracy_score(y, yhat), precision=p, recall=r, f1=f,
                roc_auc=roc_auc_score(y, score), pr_auc=average_precision_score(y, score))


def record(model: str, eval_name: str, df: pd.DataFrame, yhat, score, **extra) -> dict:
    """Bir modelin bir değerlendirme kümesindeki sonucunu hesaplar ve kaydeder.
    df: değerlendirilen küme (ex_id ve label sütunları olmalı)."""
    m = compute(df.label.values, yhat, score)
    row = dict(model=model, eval=eval_name, n=len(df), **m, **extra)

    config.RESULTS.mkdir(parents=True, exist_ok=True)
    old = pd.read_csv(RESULTS_CSV) if RESULTS_CSV.exists() else pd.DataFrame()
    new = pd.concat([old, pd.DataFrame([row])], ignore_index=True)
    new = new.drop_duplicates(["model", "eval"], keep="last")     # aynı deney tekrarlanırsa son sonuç geçerli
    new.to_csv(RESULTS_CSV, index=False)

    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(ex_id=df.ex_id.values, label=df.label.values, pred=np.asarray(yhat).astype(int),
                      score=np.asarray(score, dtype=float))).to_csv(PREDS_DIR / f"{model}__{eval_name}.csv", index=False)
    print(f"  {model:12s} {eval_name:20s} F1={m['f1']:.4f}  Acc={m['acc']:.4f}  ROC-AUC={m['roc_auc']:.4f}  PR-AUC={m['pr_auc']:.4f}")
    return row


def done(model: str, eval_name: str) -> bool:
    """Bu deney daha önce tamamlandıysa True (tekrar çalıştırmayı önlemek için)."""
    return (PREDS_DIR / f"{model}__{eval_name}.csv").exists()


def load_preds(model: str, eval_name: str) -> pd.DataFrame:
    return pd.read_csv(PREDS_DIR / f"{model}__{eval_name}.csv")


def results_table(metric: str = "f1") -> pd.DataFrame:
    """Satırlar model, sütunlar değerlendirme kümesi olan özet tablo."""
    r = pd.read_csv(RESULTS_CSV)
    t = r.pivot(index="model", columns="eval", values=metric)
    cols = [f"{t_}_{k}" for t_ in config.TASKS for k in ("test", "ctrl")]
    return t[[c for c in cols if c in t.columns]].round(4)


def mcnemar(model_a: str, model_b: str, eval_name: str) -> dict:
    """Kesin (binom) McNemar testi: iki model AYNI örneklerde farklı mı hata yapıyor?
    Yalnızca iki modelin anlaşmadığı örnekler kullanılır:
      b = A doğru, B yanlış      c = A yanlış, B doğru
    H0: b ve c eşit olasılıklı (modeller eşit başarılı). p < 0,05 -> fark anlamlı."""
    a, b = load_preds(model_a, eval_name), load_preds(model_b, eval_name)
    assert (a.ex_id.values == b.ex_id.values).all() and (a.label.values == b.label.values).all(), "Farklı örnek sırası"
    ca, cb = a.pred.values == a.label.values, b.pred.values == b.label.values
    n_ab, n_ba = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p = binomtest(min(n_ab, n_ba), n_ab + n_ba, 0.5).pvalue if n_ab + n_ba > 0 else 1.0
    better = model_a if n_ab > n_ba else model_b if n_ba > n_ab else "eşit"
    return dict(eval=eval_name, A=model_a, B=model_b, A_dogru_B_yanlis=n_ab, A_yanlis_B_dogru=n_ba,
                daha_iyi=better, p=p, anlamli=p < 0.05)
