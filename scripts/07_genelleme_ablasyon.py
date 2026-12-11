"""
Adım 7 - Görevler arası genelleme (G5) ve öğrenme oranı ablasyonu.

genelleme : M5, QA + özetleme eğitim kümeleriyle eğitilir ve eğitimde HİÇ görülmeyen diyalog görevinde test edilir.
            Görev içi M5 (diyalogla eğitilmiş) ile karşılaştırılır -> "model yeni bir görev türüne genelleşiyor mu?"
            Hesaplama kısıtı: QA 6.000 + özetleme 1.500 satır (tabakalı alt örnekleme), azami 384 token.
ablasyon  : Öğrenme oranı 1e-5 / 2e-5 / 3e-5 (QA, 6.000 eğitim satırı). YALNIZ DOĞRULAMA F1 raporlanır;
            test kümesine bakılmaz (hiperparametre seçimi test verisiyle yapılmaz).

Kullanım:
  python scripts/07_genelleme_ablasyon.py genelleme
  python scripts/07_genelleme_ablasyon.py ablasyon
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.transformer import train_eval

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "genelleme"
    if what == "genelleme":
        train_eval("M5_cross", config.DEBERTA, ["qa", "summarization"], ["dialogue"],
                   max_len=384, micro_batch=4, caps={"qa": 6000, "summarization": 1500})
    elif what == "ablasyon":
        for lr in (1e-5, 2e-5, 3e-5):
            train_eval(f"abl_lr{lr:.0e}", config.DEBERTA, ["qa"], [], lr=lr, caps={"qa": 6000})
    else:
        raise SystemExit("genelleme ya da ablasyon")
