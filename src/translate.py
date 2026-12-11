"""
Makine çevirisi yardımcıları (Helsinki-NLP OPUS-MT, transformer-big).
  EN -> TR : Helsinki-NLP/opus-mt-tc-big-en-tr   (Türkçe test kümesini oluşturmak için)
  TR -> EN : Helsinki-NLP/opus-mt-tc-big-tr-en   (Türkçe girdiyi İngilizce modele verebilmek için)
Uzun metinler cümlelere bölünerek çevrilir (çeviri modelinin uzunluk sınırını aşmamak ve kaliteyi korumak için).
"""
import re

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

EN_TR = "Helsinki-NLP/opus-mt-tc-big-en-tr"
TR_EN = "Helsinki-NLP/opus-mt-tc-big-tr-en"
_SENT = re.compile(r"(?<=[.!?])\s+")


class Translator:
    def __init__(self, name: str = None, device: str = None, tok=None, model=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = tok or AutoTokenizer.from_pretrained(name)
        self.model = (model or AutoModelForSeq2SeqLM.from_pretrained(name)).to(self.device).eval()
        self.cache = {}

    @torch.no_grad()
    def _translate_sentences(self, sents, bs=32, beams=4):
        self.cache.setdefault("", "")
        todo = [s for s in dict.fromkeys(sents) if s not in self.cache]
        for i in range(0, len(todo), bs):
            chunk = todo[i:i + bs]
            enc = self.tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.device)
            out = self.model.generate(**enc, num_beams=beams, max_new_tokens=256)
            for s, t in zip(chunk, self.tok.batch_decode(out, skip_special_tokens=True)):
                self.cache[s] = t.strip()
        return [self.cache[s] for s in sents]

    def __call__(self, texts, bs=32, beams=4):
        """Metin listesini çevirir; her metin cümlelere bölünür, cümleler toplu çevrilip yeniden birleştirilir."""
        pieces, owners = [], []
        for k, t in enumerate(texts):
            sents = [s for s in _SENT.split(str(t).strip()) if s] or [""]
            pieces += sents
            owners += [k] * len(sents)
        translated = self._translate_sentences(pieces, bs=bs, beams=beams)
        out = [[] for _ in texts]
        for k, t in zip(owners, translated):
            out[k].append(t)
        return [" ".join(x).strip() for x in out]
