"""
Adım 4 - Sonuç analizi: tablolar, grafikler, istatistiksel test ve hata analizi.
Yeniden eğitim YAPMAZ; results/ altındaki kayıtlı tahminleri ve eğitim günlüklerini kullanır.
O ana kadar hangi modeller eğitildiyse onları işler; her yeni modelden sonra tekrar çalıştırılabilir.

Çalıştırma:  python scripts/04_analiz.py

Üretilenler (results/)
  tablo_<metrik>.csv               model x değerlendirme kümesi tabloları (F1, Accuracy, Precision, Recall, ROC-AUC, PR-AUC)
  tablo_egitim.csv                 eğitim ayarları ve süreleri (hiperparametre tablosu)
  mcnemar.csv                      M5 ile diğer modellerin istatistiksel karşılaştırması
  hata_analizi_ozet.csv            M5 hata sayıları (FP / FN) ve yanıt uzunluğuna göre doğruluk
  hata_analizi_100.csv             M5'in 100 hatalı tahmini + otomatik ve elle doldurulacak kategori
  figures/sekil2_model_karsilastirma.png   genel test ve kontrollü test F1 (görev başına)
  figures/sekil3_karmasiklik_<görev>.png    karmaşıklık matrisleri
  figures/sekil4_ogrenme_<model>.png        eğitim / doğrulama kayıp ve doğrulama F1 eğrileri
  figures/sekil5_roc_pr_<görev>.png         ROC ve Precision-Recall eğrileri
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from src import config
from src.data import load_split
from src.metrics import PREDS_DIR, RESULTS_CSV, done, load_preds, mcnemar, results_table

config.FIGURES.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 220, "display.max_columns", 30)

ORDER = ["M0", "M1a", "M1b", "M2", "M3", "M4", "M5_zeroshot", "M5", "M5_mnli", "M6", "M5_cross"]
LABEL = {"M0": "M0 Uzunluk eşiği", "M1a": "M1a TF-IDF (yanıt)", "M1b": "M1b TF-IDF (kaynak+yanıt)",
         "M2": "M2 BiLSTM", "M3": "M3 Bi-encoder", "M4": "M4 BERT", "M5_zeroshot": "MNLI sıfır-atış",
         "M5": "M5 DeBERTa (ana)", "M5_mnli": "M5 DeBERTa-MNLI", "M6": "M6 DeBERTa yalnız-yanıt",
         "M5_cross": "M5 görevler arası"}
TASK_NAMES = {"qa": "Soru yanıtlama", "dialogue": "Diyalog", "summarization": "Özetleme"}

res = pd.read_csv(RESULTS_CSV)
res = res[~res.model.str.contains("@")]                      # tohum tekrarları ana tablolara girmez
models = [m for m in ORDER if m in set(res.model)] + sorted(set(res.model) - set(ORDER))
tasks = [t for t in config.TASKS if any(res["eval"].str.startswith(t))]

# ------------------------------------------------------------------
# 1. Metrik tabloları
# ------------------------------------------------------------------
for metric in ["f1", "acc", "precision", "recall", "roc_auc", "pr_auc"]:
    t = results_table(metric)
    t = t.reindex([m for m in models if m in t.index])
    t.to_csv(config.RESULTS / f"tablo_{metric}.csv")
print("=== F1 (test = genel test, ctrl = uzunluk-kontrollü test) ===")
print(pd.read_csv(config.RESULTS / "tablo_f1.csv", index_col=0).to_string())

# Eğitim ayarları tablosu
f_egitim = config.RESULTS / "egitim_ozeti.csv"
if f_egitim.exists():
    eg = pd.read_csv(f_egitim)
    eg.to_csv(config.RESULTS / "tablo_egitim.csv", index=False)
    print("\n=== Eğitim özeti ===")
    print(eg[["tag", "base_model", "batch", "lr", "max_len", "n_train", "epochs_run", "best_epoch",
              "best_val_f1", "minutes", "peak_gpu_gb"]].to_string(index=False))

# ------------------------------------------------------------------
# 2. Model karşılaştırma grafiği (genel test ve kontrollü test F1)
# ------------------------------------------------------------------
fig, axes = plt.subplots(1, len(tasks), figsize=(6.2 * len(tasks), 4.6), squeeze=False)
for ax, task in zip(axes[0], tasks):
    sub = res[res["eval"].isin([f"{task}_test", f"{task}_ctrl"])]
    ms = [m for m in models if m in set(sub.model)]
    x = np.arange(len(ms))
    for j, (kind, name) in enumerate([("test", "Genel test"), ("ctrl", "Uzunluk-kontrollü test")]):
        vals = [sub[(sub.model == m) & (sub["eval"] == f"{task}_{kind}")].f1.max() for m in ms]
        bars = ax.bar(x + (j - 0.5) * 0.38, vals, 0.38, label=name)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x, [LABEL.get(m, m) for m in ms], rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0, 1.08); ax.set_ylabel("F1 (test kümesi)"); ax.set_title(TASK_NAMES[task])
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
axes[0][0].legend(loc="lower left", fontsize=8)
plt.tight_layout(); plt.savefig(config.FIGURES / "sekil2_model_karsilastirma.png", dpi=200); plt.close()

# ------------------------------------------------------------------
# 3. Karmaşıklık matrisleri (sinir ağı modelleri)
# ------------------------------------------------------------------
NN = [m for m in ["M2", "M3", "M4", "M5_zeroshot", "M5", "M5_mnli", "M6"] if m in models]
for task in tasks:
    ms = [m for m in NN if done(m, f"{task}_test")]
    if not ms:
        continue
    fig, axes = plt.subplots(2, len(ms), figsize=(3.1 * len(ms), 6.0), squeeze=False)
    for i, kind in enumerate(["test", "ctrl"]):
        for j, m in enumerate(ms):
            ax = axes[i][j]
            if not done(m, f"{task}_{kind}"):
                ax.axis("off"); continue
            p = load_preds(m, f"{task}_{kind}")
            cm = confusion_matrix(p.label, p.pred, labels=[0, 1])
            ax.imshow(cm, cmap="Blues")
            for (r, c), v in np.ndenumerate(cm):
                ax.text(c, r, f"{v}\n(%{100 * v / cm.sum():.1f})", ha="center", va="center", fontsize=8,
                        color="white" if v > cm.max() / 2 else "black")
            ax.set_xticks([0, 1], ["Destek.", "Halüs."]); ax.set_yticks([0, 1], ["Destek.", "Halüs."])
            ax.set_xlabel("Tahmin", fontsize=8); ax.set_ylabel("Gerçek", fontsize=8)
            ax.set_title(f"{LABEL.get(m, m)}\n{'genel test' if kind == 'test' else 'kontrollü test'}", fontsize=8)
    plt.suptitle(f"Karmaşıklık matrisleri – {TASK_NAMES[task]}", fontsize=11)
    plt.tight_layout(); plt.savefig(config.FIGURES / f"sekil3_karmasiklik_{task}.png", dpi=200); plt.close()

# ------------------------------------------------------------------
# 4. Öğrenme eğrileri
#    Not: Trainer'ın yazdığı eğitim kaybı, gradyan biriktirmedeki mikro batch kayıplarının TOPLAMI olarak
#    günlüğe düşüyor; ortalama kayba çevirmek için biriktirme adımı sayısına bölünür.
# ------------------------------------------------------------------
log_dir = config.RESULTS / "logs"
eg = pd.read_csv(f_egitim) if f_egitim.exists() else pd.DataFrame(columns=["tag", "batch"])
for f in sorted(log_dir.glob("*.csv")) if log_dir.exists() else []:
    tag = f.stem
    if "@" in tag or tag.startswith("abl"):
        continue
    h = pd.read_csv(f)
    if "eval_f1" not in h:
        continue
    row = eg[eg.tag == tag]
    b = str(row.batch.iloc[0]) if len(row) else ""
    accum = int(b.split("x")[1]) if "x" in b else 1         # transformer günlükleri toplam kayıp yazar; BiLSTM/MLP ortalama
    tr = h.dropna(subset=["loss"]) if "loss" in h else pd.DataFrame()
    ev = h.dropna(subset=["eval_f1"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    if len(tr):
        ax[0].plot(tr.epoch, tr.loss / accum, alpha=0.7, label="eğitim kaybı (50 adımda bir)")
    ax[0].plot(ev.epoch, ev.eval_loss, "o-", label="doğrulama kaybı")
    ax[0].set(xlabel="Epoch", ylabel="Çapraz entropi kaybı", title=f"{tag} – kayıp"); ax[0].legend(fontsize=8)
    ax[1].plot(ev.epoch, ev.eval_f1, "o-", color="tab:green")
    best = ev.loc[ev.eval_f1.idxmax()]
    ax[1].scatter([best.epoch], [best.eval_f1], s=120, facecolors="none", edgecolors="red", label="seçilen model")
    ax[1].set(xlabel="Epoch", ylabel="Doğrulama F1", title=f"{tag} – doğrulama F1"); ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(config.FIGURES / f"sekil4_ogrenme_{tag}.png", dpi=200); plt.close()

# ------------------------------------------------------------------
# 5. ROC ve Precision-Recall eğrileri
# ------------------------------------------------------------------
for task in tasks:
    ms = [m for m in models if done(m, f"{task}_test") and m != "M5_cross"]
    if not ms:
        continue
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for i, kind in enumerate(["test", "ctrl"]):
        for m in ms:
            if not done(m, f"{task}_{kind}"):
                continue
            p = load_preds(m, f"{task}_{kind}")
            fpr, tpr, _ = roc_curve(p.label, p.score)
            pr, rc, _ = precision_recall_curve(p.label, p.score)
            r = res[(res.model == m) & (res["eval"] == f"{task}_{kind}")].iloc[0]
            lw = 2.4 if m == "M5" else 1.2
            axes[i][0].plot(fpr, tpr, lw=lw, label=f"{LABEL.get(m, m)} (AUC {r.roc_auc:.3f})")
            axes[i][1].plot(rc, pr, lw=lw, label=f"{LABEL.get(m, m)} (AP {r.pr_auc:.3f})")
        name = "genel test" if kind == "test" else "uzunluk-kontrollü test"
        axes[i][0].plot([0, 1], [0, 1], "k:", lw=0.8)
        axes[i][0].set(xlabel="Yanlış pozitif oranı", ylabel="Doğru pozitif oranı (Recall)", title=f"ROC – {name}")
        axes[i][1].set(xlabel="Recall", ylabel="Precision", title=f"Precision-Recall – {name}")
        for a in axes[i]:
            a.legend(fontsize=7, loc="lower right" if a is axes[i][0] else "lower left")
    plt.suptitle(TASK_NAMES[task]); plt.tight_layout()
    plt.savefig(config.FIGURES / f"sekil5_roc_pr_{task}.png", dpi=200); plt.close()

# ------------------------------------------------------------------
# 6. McNemar testi: M5 ile diğer her model, aynı örnekler üzerinde
# ------------------------------------------------------------------
rows = []
for task in tasks:
    for kind in ("test", "ctrl"):
        en = f"{task}_{kind}"
        if not done("M5", en):
            continue
        for other in models:
            if other != "M5" and done(other, en):
                rows.append(mcnemar("M5", other, en))
if rows:
    mc = pd.DataFrame(rows)
    mc.to_csv(config.RESULTS / "mcnemar.csv", index=False)
    print("\n=== McNemar (A = M5) ===")
    print(mc.assign(p=mc.p.map(lambda v: f"{v:.2e}")).to_string(index=False))

    print("\n=== Hedef kontrolleri (öneri formu) ===")
    for task in tasks:
        if done("M5", f"{task}_test"):
            f1 = res[(res.model == "M5") & (res["eval"] == f"{task}_test")].f1.iloc[0]
            print(f"G3 [{task}] genel test F1 = {f1:.4f}  -> hedef >= 0,85: {'SAĞLANDI' if f1 >= 0.85 else 'SAĞLANMADI'}")
        if done("M5", f"{task}_ctrl") and done("M0", f"{task}_ctrl"):
            r5 = res[(res.model == "M5") & (res["eval"] == f"{task}_ctrl")].f1.iloc[0]
            r0 = res[(res.model == "M0") & (res["eval"] == f"{task}_ctrl")].f1.iloc[0]
            p = mcnemar("M5", "M0", f"{task}_ctrl")["p"]
            ok = (r5 - r0) * 100 >= 15 and p < 0.05
            print(f"G4 [{task}] kontrollü F1: M5 {r5:.4f} - M0 {r0:.4f} = {100 * (r5 - r0):+.1f} puan, "
                  f"McNemar p = {p:.2e} -> {'SAĞLANDI' if ok else 'SAĞLANMADI'}")

# ------------------------------------------------------------------
# 7. Hata analizi (M5)
# ------------------------------------------------------------------
def auto_category(source: str, answer: str) -> str:
    """İLK GEÇİŞ için kaba otomatik kategori; asıl kategori ekip tarafından elle doldurulur."""
    src_words = set(re.findall(r"\w+", source.lower()))
    if set(re.findall(r"\d+", answer)) - set(re.findall(r"\d+", source)):
        return "sayı/tarih kaynakta yok"
    if [w for w in re.findall(r"[a-zA-Z']{4,}", answer.lower()) if w not in src_words]:
        return "kaynakta geçmeyen kelime/varlık"
    return "diğer (elle bakılmalı)"


summary, pool = [], []
for task in tasks:
    if not done("M5", f"{task}_test"):
        continue
    ev = load_split(task, "test")
    p = load_preds("M5", f"{task}_test")
    assert (ev.ex_id.values == p.ex_id.values).all()
    ev = ev.assign(pred=p.pred.values, skor=p.score.values)
    ev["dogru"] = ev.pred == ev.label
    fp, fn = int(((ev.pred == 1) & (ev.label == 0)).sum()), int(((ev.pred == 0) & (ev.label == 1)).sum())
    print(f"\n=== Hata analizi M5 [{task}]: {fp + fn} hata / {len(ev)}  (FP yanlış alarm = {fp}, FN kaçırılan halüsinasyon = {fn})")
    bins = pd.cut(ev.alen, [0, 2, 5, 10, 20, 50, 10_000], labels=["1-2", "3-5", "6-10", "11-20", "21-50", "50+"])
    ev["fp"] = (ev.pred == 1) & (ev.label == 0)
    ev["fn"] = (ev.pred == 0) & (ev.label == 1)
    by_len = ev.groupby(bins, observed=True).agg(ornek=("dogru", "size"), dogruluk=("dogru", "mean"),
                                                 FP=("fp", "sum"), FN=("fn", "sum")).round(4)
    print("Yanıt uzunluğuna (kelime) göre doğruluk:"); print(by_len.to_string())
    for b, r in by_len.iterrows():          # FP/FN o uzunluk dilimine aittir (görev toplamı değil)
        summary.append(dict(gorev=task, yanit_uzunlugu=str(b), ornek=int(r.ornek), dogruluk=r.dogruluk,
                            FP=int(r.FP), FN=int(r.FN)))
    summary.append(dict(gorev=task, yanit_uzunlugu="TOPLAM", ornek=len(ev), dogruluk=round(ev.dogru.mean(), 4),
                        FP=fp, FN=fn))
    pool.append(ev[~ev.dogru])

if pool:
    pd.DataFrame(summary).to_csv(config.RESULTS / "hata_analizi_ozet.csv", index=False)
    errs, need, parts = pd.concat(pool), 100, []
    for task in tasks:                                   # önce QA, 100'e tamamlamak için diğer görevler
        e = errs[errs.task == task]
        k = min(need, len(e))
        if k:
            parts.append(e.sample(k, random_state=config.SEED)); need -= k
    sample = pd.concat(parts)
    sample["hata_turu"] = np.where(sample.label == 1, "FN: halüsinasyon kaçırıldı", "FP: yanlış alarm")
    sample["otomatik_kategori"] = [auto_category(s, a) for s, a in zip(sample.source, sample.answer)]
    sample["manuel_kategori"] = ""      # ekipçe doldurulur: scripts/11_hata_analizi_kategori.py Excel'den aktarır
    sample["manuel_not"] = ""
    cols = ["task", "ex_id", "source", "answer", "label", "pred", "skor", "hata_turu", "otomatik_kategori",
            "manuel_kategori", "manuel_not"]
    out_path = config.RESULTS / "hata_analizi_100.csv"
    if out_path.exists():               # elle girilmiş kategorileri KORU (betik yeniden çalıştırılınca silinmesin)
        old = pd.read_csv(out_path, encoding="utf-8-sig")
        if "manuel_kategori" in old and old.manuel_kategori.fillna("").astype(str).str.strip().any():
            for c in ("manuel_kategori", "manuel_not"):
                if c in old:
                    m = {(t, e): v for t, e, v in zip(old.task, old.ex_id, old[c].fillna(""))}
                    sample[c] = [m.get((t, e), "") for t, e in zip(sample.task, sample.ex_id)]
            print("Not: mevcut elle girilmiş kategoriler korundu.")
    sample[cols].to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n{len(sample)} hatalı örnek -> results/hata_analizi_100.csv")
    print(sample.hata_turu.value_counts().to_string())
    print(sample.otomatik_kategori.value_counts().to_string())

# ------------------------------------------------------------------
# 8. Ek deneyler (varsa)
# ------------------------------------------------------------------
all_res = pd.read_csv(RESULTS_CSV)

# 8a. Görevler arası genelleme (G5): diyalogda görev içi M5 vs QA+özetleme ile eğitilen M5_cross
if {"M5", "M5_cross"} <= set(all_res.model):
    g = all_res[all_res.model.isin(["M5", "M5_cross"]) & all_res["eval"].isin(["dialogue_test", "dialogue_ctrl"])]
    if g.model.nunique() == 2:
        gt = g.pivot(index="model", columns="eval", values="f1").round(4)
        gt.loc["F1 düşüşü (M5 - M5_cross)"] = gt.loc["M5"] - gt.loc["M5_cross"]
        gt.to_csv(config.RESULTS / "tablo_genelleme.csv")
        print("\n=== G5 Görevler arası genelleme (diyalog, eğitimde görülmedi) ===")
        print(gt.to_string())

# 8b. Tekrarlanabilirlik: M5, her görev için farklı tohumlar
for task in ["qa", "dialogue", "summarization"]:
    seeds = all_res[all_res.model.str.match(r"^M5(@s\d+)?$") & all_res["eval"].str.startswith(task + "_")]
    if seeds.model.nunique() > 1:
        st = seeds.groupby("eval")[["acc", "precision", "recall", "f1", "roc_auc", "pr_auc"]].agg(["mean", "std"]).round(4)
        fname = "tablo_tohum.csv" if task == "qa" else f"tablo_tohum_{task}.csv"
        st.to_csv(config.RESULTS / fname)
        print(f"\n=== M5 {task} - {seeds.model.nunique()} tohum: ortalama ± std ===")
        print(st.to_string())
print("Not: etkin batch tüm tohumlarda 32. Yalnız QA tohum 42 mikro batch 16x2, QA 43/44 8x4 ile eğitildi; diyalog 8x4, özetleme 2x16.\n"
      "     Özetlemede tohum, 4.000 satırlık eğitim alt kümesinin seçimini de değiştirir.")

# 8c. Öğrenme oranı ablasyonu (yalnız doğrulama F1)
if f_egitim.exists():
    ab = pd.read_csv(f_egitim)
    ab = ab[ab.tag.str.startswith("abl_lr")]
    if len(ab):
        ab = ab[["tag", "lr", "n_train", "epochs_run", "best_epoch", "best_val_f1", "minutes"]].sort_values("lr")
        ab.to_csv(config.RESULTS / "tablo_ablasyon_lr.csv", index=False)
        print("\n=== Öğrenme oranı ablasyonu (QA, 6.000 eğitim satırı, yalnız doğrulama) ===")
        print(ab.to_string(index=False))

# 8d. Türkçe deney
f_tr = config.RESULTS / "turkce_sonuclar.csv"
if f_tr.exists():
    print("\n=== Türkçe girdi (makine çevirisi -> M5) vs orijinal İngilizce ===")
    print(pd.read_csv(f_tr).to_string(index=False))

print("\nGrafikler:", ", ".join(sorted(p.name for p in config.FIGURES.glob("*.png"))))
