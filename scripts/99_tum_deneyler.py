"""
Toplu çalıştırıcı: kalan tüm deneyleri SIRAYLA, gözetimsiz çalıştırır.

  - Her adım ayrı bir süreç olarak çalışır; biri hata verirse not edilir ve sonrakine geçilir.
  - Daha önce tamamlanmış deneyler kendiliğinden atlanır (sonuç dosyası varsa).
  - Tüm ekran çıktısı results/calisma_log.txt dosyasına da yazılır; en sonda analiz scripti çalışır.

Çalıştırma:  python scripts/99_tum_deneyler.py
Durdurmak için: Ctrl + C (o anki adım yarıda kalır; tekrar başlatınca bitmiş adımlar atlanır).
"""
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
LOG = ROOT / "results" / "calisma_log.txt"

# (açıklama, komut) — önem sırasına göre
STEPS = [
    ("M4 BERT - QA",                          ["scripts/03_transformer.py", "M4", "qa"]),
    ("M5-MNLI başlangıçlı DeBERTa - QA",       ["scripts/03_transformer.py", "M5_mnli", "qa"]),
    ("Sıfır-atış MNLI - 3 görev",              ["scripts/06_sifir_atis.py"]),
    ("M5 - diyalog (kaydet)",                  ["scripts/03_transformer.py", "M5", "dialogue", "--save"]),
    ("M6 - diyalog (kaydet)",                  ["scripts/03_transformer.py", "M6", "dialogue", "--save"]),
    ("M5 - özetleme (kaydet)",                 ["scripts/03_transformer.py", "M5", "summarization", "--save"]),
    ("M6 - özetleme (kaydet)",                 ["scripts/03_transformer.py", "M6", "summarization", "--save", "--batch", "8"]),
    ("Türkçe deney",                           ["scripts/08_turkce.py"]),
    ("Görevler arası genelleme",               ["scripts/07_genelleme_ablasyon.py", "genelleme"]),
    ("M2 BiLSTM + M3 bi-encoder - 3 görev",    ["scripts/05_bilstm_biencoder.py"]),
    ("M5 - QA tohum 43",                       ["scripts/03_transformer.py", "M5", "qa", "--seed", "43"]),
    ("M5 - QA tohum 44",                       ["scripts/03_transformer.py", "M5", "qa", "--seed", "44"]),
    ("Öğrenme oranı ablasyonu",                ["scripts/07_genelleme_ablasyon.py", "ablasyon"]),
    ("M5 - diyalog tohum 43",                  ["scripts/03_transformer.py", "M5", "dialogue", "--seed", "43"]),
    ("M5 - diyalog tohum 44",                  ["scripts/03_transformer.py", "M5", "dialogue", "--seed", "44"]),
    ("M5 - özetleme tohum 43",                 ["scripts/03_transformer.py", "M5", "summarization", "--seed", "43"]),
    ("M5 - özetleme tohum 44",                 ["scripts/03_transformer.py", "M5", "summarization", "--seed", "44"]),
    ("Özetleme kesme analizi",                 ["scripts/09_ozetleme_kesme_analizi.py"]),
    ("Model boyutu ve hız",                    ["scripts/10_model_boyutu_hiz.py"]),
    ("Analiz",                                 ["scripts/04_analiz.py"]),
    ("Kontrollü küme eşik analizi",            ["scripts/12_kontrollu_esik_analizi.py"]),
]


def log(msg):
    line = f"[{datetime.now():%H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log("=" * 70)
    log(f"Toplu çalıştırma başladı ({len(STEPS)} adım)")
    summary = []
    for i, (name, args) in enumerate(STEPS, 1):
        log(f"--- {i}/{len(STEPS)}: {name}")
        t0 = time.time()
        with open(LOG, "a", encoding="utf-8") as f:
            proc = subprocess.Popen([PY, "-u", *args], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace",
                                    env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
            for line in proc.stdout:
                print(line, end="", flush=True)
                if "it/s]" not in line and "s/it]" not in line:        # ilerleme çubuklarını log dosyasına yazma
                    f.write(line)
            code = proc.wait()
        dk = (time.time() - t0) / 60
        status = "TAMAM" if code == 0 else f"HATA (kod {code})"
        summary.append((name, status, dk))
        log(f"    {status} | {dk:.1f} dk")

    log("=" * 70)
    log("ÖZET")
    for name, status, dk in summary:
        log(f"  {status:14s} {dk:6.1f} dk  {name}")
    log("Bitti.")
