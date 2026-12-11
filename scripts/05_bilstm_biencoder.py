"""
Adım 5 - M2 BiLSTM ve M3 Sentence-Transformer bi-encoder (src/nn_models.py).

Kullanım:
  python scripts/05_bilstm_biencoder.py              üç görev, iki model
  python scripts/05_bilstm_biencoder.py qa           yalnız QA
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.nn_models import run_biencoder, run_bilstm

if __name__ == "__main__":
    tasks = sys.argv[1:] or config.TASKS
    for t in tasks:
        run_bilstm(t)
    for t in tasks:
        run_biencoder(t)
