"""
Türkçe girdi seçeneği için çeviri modelini (Helsinki-NLP/opus-mt-tc-big-tr-en) bir kez indirir.
İnternet açıkken, repo kök klasöründe ve sanal ortam açıkken çalıştırın:
    python app_yeni/ceviri_indir.py
Model Hugging Face önbelleğine kaydedilir; sonra demo internetsiz de çevirebilir.
"""
import os

os.environ["HF_HUB_OFFLINE"] = "0"

from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

NAME = "Helsinki-NLP/opus-mt-tc-big-tr-en"
print(f"İndiriliyor: {NAME} (birkaç yüz MB, birkaç dakika sürebilir) ...", flush=True)
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(NAME)
enc = tok(["Bu bir denemedir."], return_tensors="pt")
print("Deneme çevirisi:", tok.batch_decode(model.generate(**enc, max_new_tokens=20), skip_special_tokens=True)[0])
print("Tamam. Artık demodaki 'Girdiler Türkçe' seçeneği çalışır.")
