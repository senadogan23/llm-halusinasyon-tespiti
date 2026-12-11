"""
Projenin tüm ayarları.
Bütün scriptler değerleri buradan okur; bir ayar değişecekse yalnızca burası değiştirilir.
Böylece tüm modeller aynı koşullarda eğitilir ve karşılaştırma adil olur.
Değerler Proje Öneri Formu'nun 6.4-6.7 bölümleriyle uyumludur.
"""
from pathlib import Path

# ------------------------------------------------------------------
# Klasörler
# ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent      # repo kök klasörü
DATA_RAW = ROOT / "data" / "raw"                   # indirilen HaluEval dosyaları (git'e gitmez)
DATA_PROC = ROOT / "data" / "processed"            # temizlenmiş ve bölünmüş veri (git'e gitmez)
RESULTS = ROOT / "results"                         # sonuç tabloları (git'e gider)
FIGURES = RESULTS / "figures"                      # grafikler (git'e gider)
MODELS = ROOT / "models"                           # eğitilmiş modeller (büyük, git'e gitmez)

# ------------------------------------------------------------------
# Tekrarlanabilirlik
# ------------------------------------------------------------------
SEED = 42                      # tüm rastgele işlemler için sabit tohum
SEEDS = (42, 43, 44)           # ana model 3 farklı tohumla tekrarlanır -> ortalama ± std

# ------------------------------------------------------------------
# Veri
# ------------------------------------------------------------------
TASKS = ["qa", "dialogue", "summarization"]
HALUEVAL_URL = "https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/{task}_data.json"
SPLIT = (0.70, 0.15, 0.15)     # eğitim / doğrulama / test
CTRL_MAX_DIFF = 3              # uzunluk-kontrollü küme: eş yanıtlar arası fark <= 3 kelime

# ------------------------------------------------------------------
# Hazır (önceden eğitilmiş) modeller - Hugging Face adları
# ------------------------------------------------------------------
BERT = "bert-base-uncased"                          # M4
DEBERTA = "microsoft/deberta-v3-base"               # M5 (ana model) ve M6
DEBERTA_MNLI = "MoritzLaurer/DeBERTa-v3-base-mnli"  # M5-MNLI ve sıfır-atış
SBERT = "sentence-transformers/all-MiniLM-L6-v2"    # M3

# Azami token uzunluğu (form 6.4). Uzun kaynaklarda yanıt korunur, kaynak kesilir.
MAX_LEN = {"qa": 256, "dialogue": 256, "summarization": 512}

# ------------------------------------------------------------------
# Transformer eğitimi: M4, M5, M6, M5-MNLI (form 6.7)
# ------------------------------------------------------------------
LR = 2e-5                      # öğrenme oranı
WEIGHT_DECAY = 0.01            # AdamW ağırlık azaltma
WARMUP_RATIO = 0.10            # ilk %10 adımda öğrenme oranı 0'dan yükselir, sonra doğrusal azalır
EPOCHS = 4                     # en fazla 4 epoch
EARLY_STOP_PATIENCE = 1        # doğrulama F1 1 epoch iyileşmezse dur
EFFECTIVE_BATCH = 32           # etkin batch = mikro batch x gradyan biriktirme
MICRO_BATCH = {"qa": 8, "dialogue": 8, "summarization": 2}    # 8 GB GPU'da bellek taşmasın (etkin batch yine 32)
FP16 = True                    # karma hassasiyet: daha az bellek, daha hızlı eğitim
ANSWER_MAX_WORDS = 100         # çok uzun yanıtlar 100 kelimede kırpılır (kaynağa yer kalsın)

# Hesaplama kısıtı: özetleme belgeleri çok uzun (ort. 663 kelime).
# Transformer eğitiminde özetleme için tabakalı alt örnekleme (form 6.7). None = tamamı.
TRAIN_CAP = {"qa": None, "dialogue": None, "summarization": 4000}
VAL_CAP = {"qa": None, "dialogue": None, "summarization": 1000}

# ------------------------------------------------------------------
# M2 BiLSTM (form 6.6, 6.7)
# ------------------------------------------------------------------
LSTM = dict(vocab_size=30000, emb_dim=128, hidden=128, dropout=0.3,
            lr=1e-3, batch=64, epochs=15, patience=3,
            max_len_source={"qa": 256, "dialogue": 256, "summarization": 512},
            max_len_answer={"qa": 64, "dialogue": 64, "summarization": 128})

# ------------------------------------------------------------------
# M1 TF-IDF + Lojistik Regresyon
# ------------------------------------------------------------------
TFIDF = dict(max_features=10000, ngram_range=(1, 2), min_df=2)
