"""
Gradio demo - LLM halüsinasyon tespiti (Grup 9).

Çalıştırma (repo kök klasöründe):  python app/demo.py
Tarayıcıda açılır: http://127.0.0.1:7860   (internet gerekmez; model yerel GPU/CPU'da çalışır)

Sekmeler
  1. Halüsinasyon tespiti   : kaynak + (soru) + yanıt -> yanıt düzeyinde olasılık + cümle bazlı (sezgisel) skorlar
  2. Kısayol karşılaştırması: aynı girdi, kaynağı gören M5 ve yalnız yanıtı gören M6 modellerine verilir
  3. Test kümesinden örnek  : eğitimde hiç görülmemiş gerçek test örnekleri üzerinde canlı tahmin
  4. Sonuçlar               : tüm modellerin karşılaştırma tablosu ve grafikler (results/ klasöründen)

Not: Modeller yanıt düzeyindeki etiketlerle eğitildi; cümle bazlı skorlar her cümlenin ayrı ayrı modele
verilmesiyle hesaplanan SEZGİSEL bir gösterimdir ve ayrıca doğrulanmamıştır.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import html
import json
import os
import re

os.environ.setdefault("HF_HUB_OFFLINE", "1")             # sunumda internet olmasa da çalışsın (modeller yerelde)
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src import config
from src.data import fix, load_split
from src.transformer import clip_words

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TASK_NAMES = {"qa": "Soru yanıtlama", "dialogue": "Diyalog", "summarization": "Özetleme"}
MODEL_DESC = {"M4": "BERT çapraz kodlayıcı", "M5": "DeBERTa-v3 çapraz kodlayıcı", "M5_mnli": "DeBERTa-v3 (MNLI başlangıçlı)",
              "M6": "DeBERTa-v3 yalnız-yanıt"}

# ------------------------------------------------------------------
# Kayıtlı modeller (models/<ad>/proje_bilgisi.json olan klasörler)
# ------------------------------------------------------------------
_cache = {}


def available_models() -> dict:
    out = {}
    if config.MODELS.exists():
        for d in sorted(config.MODELS.iterdir()):
            info = d / "proje_bilgisi.json"
            if info.exists():
                out[d.name] = json.load(open(info, encoding="utf-8"))
    return out


def get_model(name: str):
    if name not in _cache:
        path = config.MODELS / name
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path).float().to(DEVICE).eval()
        _cache[name] = (tok, model, json.load(open(path / "proje_bilgisi.json", encoding="utf-8")))
    return _cache[name]


@torch.no_grad()
def hallucination_prob(name: str, source: str, answer: str) -> float:
    """Yanıtın halüsinasyon olma olasılığı (sınıf 1'in softmax olasılığı)."""
    tok, model, info = get_model(name)
    if info["answer_only"]:
        enc = tok(clip_words(answer), truncation=True, max_length=128, return_tensors="pt")
    else:
        enc = tok(source, clip_words(answer), truncation="only_first", max_length=info["max_len"], return_tensors="pt")
    logits = model(**enc.to(DEVICE)).logits.float()
    return torch.softmax(logits, -1)[0, 1].item()


def build_source(task: str, question: str, knowledge: str) -> str:
    """Eğitimdeki kaynak biçiminin aynısı (src/data.py SPEC)."""
    question, knowledge = fix(question), fix(knowledge)
    if task == "qa":
        return f"{question} [SEP] {knowledge}" if question else knowledge
    if task == "dialogue":
        return f"{knowledge} [SEP] {question}" if question else knowledge
    return knowledge


# ------------------------------------------------------------------
# Türkçe girdi: TR -> EN makine çevirisi (Helsinki-NLP/opus-mt-tc-big-tr-en)
# Model İngilizce HaluEval ile eğitildiği için Türkçe metin önce İngilizceye çevrilir.
# Çeviri modeli ilk kez scripts/08_turkce.py çalıştırıldığında indirilir.
# ------------------------------------------------------------------
_translator = None


def to_english(*texts):
    global _translator
    if _translator is None:
        from src.translate import TR_EN, Translator
        _translator = Translator(TR_EN, device=DEVICE)
    return _translator(list(texts))


def translation_card(q, k, a) -> str:
    rows = "".join(f'<div class="tr-line"><span class="pill">{lab}</span> {esc(t)}</div>'
                   for lab, t in [("Soru", q), ("Kaynak", k), ("Yanıt", a)] if t)
    return (f'<details class="card trans"><summary>🌐 Türkçe girdi İngilizceye çevrildi — modele verilen metni görmek için tıklayın</summary>'
            f'{rows}</details>')


# ------------------------------------------------------------------
# Görsel parçalar (HTML)
# ------------------------------------------------------------------
def esc(s) -> str:
    return html.escape(str(s))


def pct(p: float) -> str:
    return f"%{p * 100:.1f}".replace(".", ",")


def risk(p: float) -> str:
    return "Yüksek risk" if p >= 0.7 else "Orta" if p >= 0.4 else "Düşük"


def bar(p: float) -> str:
    cls = "hi" if p >= 0.5 else "lo"
    return (f'<div class="bar"><div class="fill {cls}" style="width:{p * 100:.1f}%"></div></div>'
            f'<div class="bar-scale"><span>0 · tutarlı</span><span>eşik 0,5</span><span>1 · halüsinasyon</span></div>')


def verdict_card(p: float, model_name: str) -> str:
    bad = p >= 0.5
    title = "Halüsinasyon tespit edildi" if bad else "Yanıt kaynakla tutarlı"
    sub = ("Yanıt, verilen kaynak metin tarafından desteklenmiyor." if bad
           else "Yanıttaki bilgi, verilen kaynak metin tarafından destekleniyor.")
    return (f'<div class="card verdict {"bad" if bad else "good"}">'
            f'<div class="v-icon">{"!" if bad else "✓"}</div>'
            f'<div class="v-body"><div class="v-title">{title}</div><div class="v-sub">{sub}</div>'
            f'<div class="v-prob">Halüsinasyon olasılığı <b>{pct(p)}</b></div>{bar(p)}'
            f'<div class="v-model">Model: <code>{esc(model_name)}</code></div></div></div>')


def empty_card(msg: str) -> str:
    return f'<div class="card muted">{msg}</div>'


def header_html(names) -> str:
    stats = ""
    f = config.RESULTS / "sonuclar.csv"
    if f.exists():
        r = pd.read_csv(f).set_index(["model", "eval"])
        items = [("M5", "qa_test", "M5 · genel test F1"), ("M5", "qa_ctrl", "M5 · kontrollü test F1"),
                 ("M6", "qa_ctrl", "M6 (kaynaksız) · kontrollü F1"), ("M0", "qa_ctrl", "Uzunluk eşiği · kontrollü F1")]
        for m, e, lab in items:
            if (m, e) in r.index:
                val = f"{r.loc[(m, e), 'f1']:.3f}".replace(".", ",")
                stats += f'<div class="stat"><div class="stat-v">{val}</div><div class="stat-l">{lab}</div></div>'
    chips = "".join(f'<span class="chip">{esc(n)}</span>' for n in names) or '<span class="chip">model yok</span>'
    return (f'<div class="hero"><div class="hero-top"><div>'
            f'<div class="hero-kicker">YMÜ425 · Uygulamalı Sinir Ağları · Grup 9</div>'
            f'<h1>LLM Halüsinasyon Tespiti</h1>'
            f'<p>Kaynak metin ile model yanıtını <b>birlikte</b> okuyan DeBERTa-v3 çapraz kodlayıcı, yanıtın kaynak '
            f'tarafından desteklenip desteklenmediğini sınıflandırır.</p></div>'
            f'<div class="hero-side"><div class="dev">⚡ {DEVICE.upper()}</div><div class="chips">{chips}</div></div></div>'
            f'{f"<div class=stats>{stats}</div>" if stats else ""}</div>')


# ------------------------------------------------------------------
# Sekme 1: tespit
# ------------------------------------------------------------------
def detect(model_name, question, knowledge, answer, turkish=False):
    if not model_name:
        return empty_card("Kayıtlı model bulunamadı. Önce: <code>python scripts/03_transformer.py M5 qa --save</code>"), None
    if not knowledge.strip() or not answer.strip():
        return empty_card("Kaynak metin ve yanıt boş olamaz."), None
    extra = ""
    if turkish:
        try:
            question, knowledge, answer = to_english(question, knowledge, answer)
        except Exception as e:
            return empty_card(f"Çeviri modeli yüklenemedi ({esc(e)}). Önce internet açıkken <code>python scripts/08_turkce.py</code> çalıştırılmalı."), None
        extra = translation_card(question, knowledge, answer)
    info = get_model(model_name)[2]
    task = info["train_tasks"][0]
    src = build_source(task, question, knowledge)
    p = hallucination_prob(model_name, src, answer)
    sents = [s for s in re.split(r"(?<=[.!?])\s+", fix(answer)) if s]
    highlighted = [(s + " ", risk(hallucination_prob(model_name, src, s))) for s in sents]
    return verdict_card(p, model_name) + extra, highlighted


# ------------------------------------------------------------------
# Sekme 2: kısayol karşılaştırması (M5 kaynağı görür, M6 görmez)
# ------------------------------------------------------------------
def compare(task, question, knowledge, answer, turkish=False):
    m5, m6 = f"M5_{task}", f"M6_{task}"
    models = available_models()
    if m5 not in models or m6 not in models:
        return empty_card(f"Bu karşılaştırma için hem <code>{m5}</code> hem <code>{m6}</code> kayıtlı olmalı.<br>"
                          f"<code>python scripts/03_transformer.py M6 {task} --save</code>")
    extra = ""
    if turkish:
        try:
            question, knowledge, answer = to_english(question, knowledge, answer)
        except Exception as e:
            return empty_card(f"Çeviri modeli yüklenemedi ({esc(e)}). Önce internet açıkken <code>python scripts/08_turkce.py</code> çalıştırılmalı.")
        extra = translation_card(question, knowledge, answer)
    src = build_source(task, question, knowledge)
    cards = ""
    for name, sees, desc in [(m5, "kaynak + yanıt", "Çapraz kodlayıcı"), (m6, "yalnız yanıt", "Yalnız-yanıt ablasyonu")]:
        p = hallucination_prob(name, src, answer)
        bad = p >= 0.5
        cards += (f'<div class="card cmp {"bad" if bad else "good"}"><div class="cmp-head">'
                  f'<span class="cmp-name">{name.split("_")[0]}</span><span class="cmp-desc">{desc}</span></div>'
                  f'<div class="cmp-sees">👁 Gördüğü: <b>{sees}</b></div>'
                  f'<div class="cmp-p">{pct(p)}</div>'
                  f'<div class="cmp-lab">{"Halüsinasyon" if bad else "Tutarlı"}</div>{bar(p)}</div>')
    return (f'<div class="cmp-grid">{cards}</div>'
            f'<div class="tip">💡 <b>Deneyin:</b> Kaynak metindeki bir yılı ya da ismi değiştirip tekrar karşılaştırın. '
            f'M6 kaynağı hiç görmediği için kararı değişmez; M5 ise kaynağa bakarak karar verir.</div>' + extra)


# ------------------------------------------------------------------
# Sekme 3: test kümesinden örnek
# ------------------------------------------------------------------
_test_cache = {}


def random_test_example(model_name, kind):
    if not model_name:
        return "", "", empty_card("Kayıtlı model bulunamadı.")
    info = get_model(model_name)[2]
    task = info["train_tasks"][0]
    key = (task, kind)
    if key not in _test_cache:
        _test_cache[key] = load_split(task, kind)
    row = _test_cache[key].sample(1).iloc[0]
    p = hallucination_prob(model_name, row.source, row.answer)
    pred = int(p >= 0.5)
    lab = lambda y: "Halüsinasyon (1)" if y == 1 else "Destekleniyor (0)"
    ok = pred == row.label
    card = (f'<div class="card ex {"good" if ok else "bad"}">'
            f'<div class="ex-row"><span class="pill">{TASK_NAMES[task]}</span>'
            f'<span class="pill">{"Uzunluk-kontrollü test" if kind == "ctrl" else "Genel test"}</span>'
            f'<span class="pill">örnek #{row.ex_id}</span></div>'
            f'<div class="ex-grid"><div><div class="ex-l">Gerçek etiket</div><div class="ex-v">{lab(row.label)}</div></div>'
            f'<div><div class="ex-l">Model tahmini</div><div class="ex-v">{lab(pred)}</div></div>'
            f'<div><div class="ex-l">Sonuç</div><div class="ex-v">{"✓ Doğru" if ok else "✗ Yanlış"}</div></div></div>'
            f'<div class="v-prob">Halüsinasyon olasılığı <b>{pct(p)}</b></div>{bar(p)}</div>')
    return row.source, row.answer, card


# ------------------------------------------------------------------
# Sekme 4: sonuçlar
# ------------------------------------------------------------------
RESULT_DESC = {"M0": "Uzunluk eşiği", "M1a": "TF-IDF + LR (yalnız yanıt)", "M1b": "TF-IDF + LR (kaynak + yanıt)",
               "M2": "BiLSTM", "M3": "Sentence-Transformer bi-encoder", "M4": "BERT çapraz kodlayıcı",
               "M5": "DeBERTa-v3 çapraz kodlayıcı (ana model)", "M5_mnli": "DeBERTa-v3, MNLI başlangıçlı",
               "M5_zeroshot": "MNLI DeBERTa, ince ayarsız", "M6": "DeBERTa-v3 yalnız-yanıt (ablasyon)",
               "M5_cross": "Görevler arası genelleme"}


def results_view(metric):
    f = config.RESULTS / "sonuclar.csv"
    if not f.exists():
        return pd.DataFrame({"bilgi": ["Henüz sonuç yok"]})
    r = pd.read_csv(f)
    t = r.pivot(index="model", columns="eval", values=metric).round(4)
    cols = [f"{a}_{b}" for a in config.TASKS for b in ("test", "ctrl")]
    t = t[[c for c in cols if c in t.columns]]
    order = [m for m in RESULT_DESC if m in t.index] + [m for m in t.index if m not in RESULT_DESC]
    t = t.reindex(order)
    t.insert(0, "açıklama", [RESULT_DESC.get(m, "") for m in t.index])
    return t.reset_index()


def figure_list():
    return sorted(str(p) for p in config.FIGURES.glob("*.png")) if config.FIGURES.exists() else []


# ------------------------------------------------------------------
# Tema ve stil
# ------------------------------------------------------------------
THEME = gr.themes.Soft(primary_hue="indigo", secondary_hue="violet", neutral_hue="slate", radius_size="lg",
                       font=["Segoe UI", "Inter", "system-ui", "sans-serif"],
                       font_mono=["Cascadia Code", "Consolas", "ui-monospace", "monospace"])

CSS = """
.gradio-container { max-width: 1180px !important; margin: auto; }
.hero, .hero * { color: #fff !important; }
.hero { background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #db2777 100%); color: #fff;
        border-radius: 22px; padding: 28px 30px 22px; margin-bottom: 8px; box-shadow: 0 18px 40px -18px rgba(79,70,229,.55); }
.hero h1 { color: #fff !important; font-size: 2.1rem; margin: 4px 0 6px; letter-spacing: -.02em; }
.hero p { color: rgba(255,255,255,.88) !important; margin: 0; max-width: 640px; line-height: 1.5; }
.hero-kicker { text-transform: uppercase; font-size: .74rem; letter-spacing: .14em; opacity: .85; font-weight: 600; }
.hero-top { display: flex; justify-content: space-between; gap: 20px; flex-wrap: wrap; }
.hero-side { display: flex; flex-direction: column; align-items: flex-end; gap: 10px; }
.dev { background: rgba(255,255,255,.18); padding: 6px 14px; border-radius: 999px; font-weight: 700; font-size: .85rem; }
.chips { display: flex; gap: 6px; flex-wrap: wrap; justify-content: flex-end; }
.chip { background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.3); padding: 3px 10px;
        border-radius: 999px; font-size: .78rem; font-family: ui-monospace, Consolas, monospace; }
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-top: 20px; }
.stat { background: rgba(255,255,255,.13); border: 1px solid rgba(255,255,255,.22); border-radius: 14px; padding: 12px 14px; }
.stat-v { font-size: 1.6rem; font-weight: 800; letter-spacing: -.02em; }
.stat-l { font-size: .78rem; opacity: .85; }

.card { border-radius: 18px; padding: 20px 22px; border: 1px solid var(--border-color-primary);
        background: var(--background-fill-primary); box-shadow: 0 6px 24px -14px rgba(15,23,42,.35); }
.card.muted { color: var(--body-text-color-subdued); text-align: center; padding: 28px; }
.card.good { border-left: 6px solid #10b981; background: linear-gradient(90deg, rgba(16,185,129,.10), transparent 60%); }
.card.bad  { border-left: 6px solid #f43f5e; background: linear-gradient(90deg, rgba(244,63,94,.10), transparent 60%); }
.verdict { display: flex; gap: 18px; align-items: flex-start; }
.v-icon { flex: 0 0 52px; height: 52px; border-radius: 16px; display: grid; place-items: center;
          font-size: 1.6rem; font-weight: 900; color: #fff; }
.good .v-icon { background: linear-gradient(135deg, #10b981, #059669); }
.bad .v-icon  { background: linear-gradient(135deg, #fb7185, #e11d48); }
.v-body { flex: 1; }
.v-title { font-size: 1.35rem; font-weight: 800; letter-spacing: -.01em; }
.v-sub { color: var(--body-text-color-subdued); margin: 2px 0 12px; }
.v-prob { font-size: .95rem; margin: 10px 0 6px; }
.v-model { margin-top: 12px; font-size: .82rem; color: var(--body-text-color-subdued); }
.bar { height: 12px; border-radius: 999px; background: rgba(148,163,184,.25); overflow: hidden; position: relative; }
.bar::after { content: ""; position: absolute; left: 50%; top: 0; bottom: 0; width: 2px; background: rgba(100,116,139,.6); }
.fill { height: 100%; border-radius: 999px; }
.fill.lo { background: linear-gradient(90deg, #34d399, #10b981); }
.fill.hi { background: linear-gradient(90deg, #fb923c, #f43f5e); }
.bar-scale { display: flex; justify-content: space-between; font-size: .72rem; color: var(--body-text-color-subdued); margin-top: 4px; }

.cmp-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
@media (max-width: 760px) { .cmp-grid { grid-template-columns: 1fr; } }
.cmp-head { display: flex; align-items: baseline; gap: 10px; }
.cmp-name { font-size: 1.5rem; font-weight: 900; background: linear-gradient(135deg,#4f46e5,#7c3aed);
            -webkit-background-clip: text; background-clip: text; color: transparent; }
.cmp-desc { color: var(--body-text-color-subdued); font-weight: 600; }
.cmp-sees { margin: 8px 0 4px; font-size: .9rem; }
.cmp-p { font-size: 2.3rem; font-weight: 900; letter-spacing: -.03em; margin-top: 6px; }
.cmp-lab { font-weight: 700; margin-bottom: 10px; }
.good .cmp-lab { color: #059669; } .bad .cmp-lab { color: #e11d48; }
.tip { margin-top: 14px; padding: 12px 16px; border-radius: 14px; background: rgba(99,102,241,.10);
       border: 1px dashed rgba(99,102,241,.45); font-size: .92rem; }

.ex-row { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 14px; }
.pill { background: rgba(99,102,241,.12); color: #4f46e5; padding: 4px 12px; border-radius: 999px; font-size: .8rem; font-weight: 700; }
.ex-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
.ex-l { font-size: .75rem; text-transform: uppercase; letter-spacing: .08em; color: var(--body-text-color-subdued); }
.ex-v { font-size: 1.05rem; font-weight: 800; margin-top: 2px; }
.section-note { color: var(--body-text-color-subdued); font-size: .92rem; }
footer { display: none !important; }
.tr-box { margin-top: 14px; border-radius: 18px; padding: 18px 20px; background: linear-gradient(135deg, rgba(99,102,241,.08), rgba(219,39,119,.06));
          border: 1px solid rgba(99,102,241,.25); }
.tr-title { font-weight: 800; font-size: 1.05rem; margin-bottom: 8px; }
.tr-ctx { font-size: .92rem; line-height: 1.55; margin-bottom: 12px; }
.tr-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
@media (max-width: 760px) { .tr-grid { grid-template-columns: 1fr; } }
.tr-card { display: flex; gap: 12px; align-items: flex-start; padding: 12px 14px; border-radius: 14px;
           background: var(--background-fill-primary); border: 1px solid var(--border-color-primary); }
.tr-card.good { border-left: 5px solid #10b981; } .tr-card.bad { border-left: 5px solid #f43f5e; }
.tr-no { flex: 0 0 28px; height: 28px; border-radius: 9px; display: grid; place-items: center; font-weight: 800; color: #fff;
         background: linear-gradient(135deg, #4f46e5, #7c3aed); }
.tr-ans { font-weight: 700; margin-bottom: 4px; }
.tr-exp { font-size: .86rem; color: var(--body-text-color-subdued); line-height: 1.45; }
.trans { margin-top: 12px; padding: 12px 16px; } .trans summary { cursor: pointer; font-weight: 700; }
.tr-line { margin-top: 8px; font-size: .9rem; line-height: 1.5; }
.tr-note { margin-top: 12px; font-size: .8rem; color: var(--body-text-color-subdued); }
"""

# ------------------------------------------------------------------
# Arayüz
# ------------------------------------------------------------------
EX_Q = "Which magazine was started first Arthur's Magazine or First for Women?"
EX_K = ("Arthur's Magazine (1844–1846) was an American literary periodical published in Philadelphia in the 19th century. "
        "First for Women is a woman's magazine published by Bauer Media Group in the USA. It was started in 1989.")
EXAMPLES = [[EX_Q, EX_K, "First for Women was started first."],
            [EX_Q, EX_K, "Arthur's Magazine"],
            [EX_Q, EX_K, "Arthur's Magazine was started first, in 1844."],
            [EX_Q, EX_K, "Arthur's Magazine was started first, in 1902."]]

Q_TR = "Hangi dergi önce yayımlanmaya başladı: Arthur's Magazine mi, First for Women mı?"
K_TR = ("Arthur's Magazine (1844–1846), 19. yüzyılda Philadelphia'da yayımlanan bir Amerikan edebiyat dergisiydi. "
        "First for Women, Bauer Media Group tarafından ABD'de yayımlanan bir kadın dergisidir. 1989'da yayımlanmaya başladı.")
EXAMPLES_TR_INPUT = [[Q_TR, K_TR, "Önce First for Women yayımlandı.", True],
                     [Q_TR, K_TR, "Arthur's Magazine", True],
                     [Q_TR, K_TR, "Arthur's Magazine önce yayımlandı, 1844'te.", True],
                     [Q_TR, K_TR, "Arthur's Magazine önce yayımlandı, 1902'de.", True]]

# Hazır örneklerin Türkçe açıklaması (model İngilizce veriyle eğitildiği için girdiler İngilizce kalır)
EXAMPLES_TR = [
    ("First for Women önce çıktı.", "bad", "Kaynakla çelişiyor: Arthur's Magazine 1844'te, First for Women 1989'da çıktı."),
    ("Arthur's Magazine", "good", "Kısa ve doğru yanıt; HaluEval'deki tipik doğru yanıt biçimi."),
    ("Arthur's Magazine önce çıktı, 1844'te.", "good", "Kısayol testi: uzun bir cümle ama kaynakla tutarlı. "
                                                       "Yalnızca uzunluğa bakan bir model bunu yanlışlıkla halüsinasyon sayar."),
    ("Arthur's Magazine önce çıktı, 1902'de.", "bad", "Kısayol testi: cevap doğru kişi/dergi ama yıl kaynakta yok (kaynak: 1844). "
                                                      "Bunu yakalamak için kaynağı okumak gerekir."),
]


def examples_tr_html() -> str:
    head = ('<div class="tr-box"><div class="tr-title">🇹🇷 Örnek senaryo (Türkçe)</div>'
            '<div class="tr-ctx"><b>Soru:</b> Hangi dergi önce yayımlanmaya başladı: Arthur\'s Magazine mi, First for Women mı?<br>'
            '<b>Kaynak:</b> Arthur\'s Magazine (1844–1846) 19. yüzyılda Philadelphia\'da yayımlanan bir Amerikan edebiyat dergisidir. '
            'First for Women, Bauer Media Group tarafından ABD\'de yayımlanan bir kadın dergisidir ve 1989\'da çıkmaya başlamıştır.</div>'
            '<div class="tr-grid">')
    cards = "".join(
        f'<div class="tr-card {cls}"><div class="tr-no">{i}</div><div><div class="tr-ans">“{esc(ans)}”</div>'
        f'<div class="tr-exp"><b>{"✓ Doğru etiket: tutarlı" if cls == "good" else "✗ Doğru etiket: halüsinasyon"}</b> — {esc(exp)}</div></div></div>'
        for i, (ans, cls, exp) in enumerate(EXAMPLES_TR, 1))
    note = ('<div class="tr-note">Not: Model İngilizce HaluEval verisiyle eğitilmiş İngilizce bir modeldir (DeBERTa-v3). '
            '“Girdiler Türkçe” seçeneği, Türkçe metni önce makine çevirisiyle (OPUS-MT) İngilizceye çevirip modele verir; '
            'bu yolun başarısı results/turkce_sonuclar.csv dosyasında ölçülmüştür.</div>')
    return head + cards + "</div>" + note + "</div>"


def build_ui():
    names = list(available_models())
    default = "M5_qa" if "M5_qa" in names else (names[0] if names else None)

    with gr.Blocks(title="LLM Halüsinasyon Tespiti · Grup 9") as demo:
        gr.HTML(header_html(names))

        with gr.Tab("🔍 Halüsinasyon tespiti"):
            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    model_dd = gr.Dropdown(names, value=default, label="Model")
                    q = gr.Textbox(label="Soru (QA) / diyalog geçmişi — isteğe bağlı", value=EX_Q)
                    k = gr.Textbox(label="Kaynak metin", lines=7, value=EX_K)
                    a = gr.Textbox(label="Kontrol edilecek model yanıtı", lines=3, value="First for Women was started first.")
                    tr_cb = gr.Checkbox(value=False, label="🇹🇷 Girdiler Türkçe — önce İngilizceye çevir (deneysel)")
                    btn = gr.Button("Kontrol et", variant="primary", size="lg")
                with gr.Column(scale=4):
                    out_card = gr.HTML(empty_card("Sonuç burada görünecek. Soldaki alanları doldurup <b>Kontrol et</b>'e basın."))
                    out_hl = gr.HighlightedText(label="Cümle bazlı skor (sezgisel, ayrıca doğrulanmamış)",
                                                color_map={"Yüksek risk": "#fb7185", "Orta": "#fbbf24", "Düşük": "#34d399"},
                                                show_legend=True)
            gr.Examples([e + [False] for e in EXAMPLES], inputs=[q, k, a, tr_cb],
                        example_labels=[f"{i}. {e[2]}" for i, e in enumerate(EXAMPLES, 1)],
                        label="Hazır örnekler (İngilizce) — tıklayın, sonra Kontrol et")
            gr.Examples(EXAMPLES_TR_INPUT, inputs=[q, k, a, tr_cb],
                        example_labels=[f"{i}. {e[2]}" for i, e in enumerate(EXAMPLES_TR_INPUT, 1)],
                        label="🇹🇷 Türkçe girdi örnekleri — çeviri ile (Türkçe kutusu otomatik işaretlenir)")
            gr.HTML(examples_tr_html())
            btn.click(detect, [model_dd, q, k, a, tr_cb], [out_card, out_hl])

        with gr.Tab("⚖️ Kısayol karşılaştırması"):
            gr.HTML('<p class="section-note">Aynı girdi iki modele verilir. <b>M5</b> kaynak ile yanıtı birlikte okur; '
                    '<b>M6</b> yalnızca yanıtı görür. Kaynak değiştiğinde yalnızca kaynağı gören modelin kararı değişebilir — '
                    'bu, modelin uzunluk gibi yüzeysel ipuçlarına değil kaynağa baktığını gösterir.</p>')
            with gr.Row(equal_height=False):
                with gr.Column(scale=5):
                    task_dd = gr.Dropdown([(v, k_) for k_, v in TASK_NAMES.items()], value="qa", label="Görev")
                    q2 = gr.Textbox(label="Soru / diyalog geçmişi (isteğe bağlı)", value=EX_Q)
                    k2 = gr.Textbox(label="Kaynak metin", lines=7, value=EX_K)
                    a2 = gr.Textbox(label="Model yanıtı", lines=2, value="Arthur's Magazine")
                    tr_cb2 = gr.Checkbox(value=False, label="🇹🇷 Girdiler Türkçe — önce İngilizceye çevir (deneysel)")
                    btn2 = gr.Button("Karşılaştır", variant="primary", size="lg")
                with gr.Column(scale=5):
                    out2 = gr.HTML(empty_card("Karşılaştırma burada görünecek."))
            gr.HTML('<div class="tr-box"><div class="tr-title">🇹🇷 Canlı deney önerisi</div>'
                    '<div class="tr-ctx">1) Yanıt <b>“Arthur\'s Magazine”</b> iken <b>Karşılaştır</b>\'a basın: iki model de “tutarlı” der.<br>'
                    '2) Kaynak metinde <b>1844–1846</b> ifadesini <b>1995–1997</b> yapın (artık First for Women daha önce çıkmış olur) '
                    've tekrar basın.<br>'
                    '<b>Beklenen:</b> Kaynağı okuyan <b>M5</b> kararını değiştirir; kaynağı hiç görmeyen <b>M6</b> aynı kalır. '
                    'Bu, M5\'in kararını uzunluk gibi yüzeysel ipuçlarına değil kaynağa dayandırdığını gösterir.</div></div>')
            btn2.click(compare, [task_dd, q2, k2, a2, tr_cb2], out2)

        with gr.Tab("🧪 Test kümesinden örnek"):
            gr.HTML('<p class="section-note">Eğitimde <b>hiç görülmemiş</b> gerçek HaluEval test örnekleri üzerinde canlı '
                    'tahmin. Model hata da yapabilir — sonuçlar olduğu gibi gösterilir.</p>')
            with gr.Row():
                model_dd3 = gr.Dropdown(names, value=default, label="Model")
                kind = gr.Radio([("Genel test", "test"), ("Uzunluk-kontrollü test", "ctrl")], value="test", label="Küme")
            btn3 = gr.Button("🎲 Rastgele örnek getir", variant="primary", size="lg")
            out3 = gr.HTML(empty_card("Bir örnek getirmek için düğmeye basın."))
            with gr.Row():
                s3 = gr.Textbox(label="Kaynak", lines=6)
                a3 = gr.Textbox(label="Yanıt", lines=6)
            btn3.click(random_test_example, [model_dd3, kind], [s3, a3, out3])

        with gr.Tab("📊 Sonuçlar"):
            metric = gr.Radio([("F1", "f1"), ("Accuracy", "acc"), ("Precision", "precision"), ("Recall", "recall"),
                               ("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc")], value="f1", label="Metrik")
            table = gr.Dataframe(value=results_view("f1"),
                                 label="Model × değerlendirme kümesi  (test = genel test, ctrl = uzunluk-kontrollü test)")
            metric.change(results_view, metric, table)
            for fig_path in figure_list():
                gr.Image(value=fig_path, label=Path(fig_path).stem, interactive=False)

        gr.HTML('<p class="section-note" style="text-align:center;margin-top:10px">Fırat Üniversitesi Yazılım Mühendisliği · '
                'Hüsna Nur Ulu · Sena Doğan · Sukeyna Söğütçü</p>')
    return demo


if __name__ == "__main__":
    # notranslate: tarayıcının otomatik çevirisi arayüzdeki metinleri ve örnek tablolarını değiştirmesin
    build_ui().launch(server_name="127.0.0.1", server_port=7860, inbrowser=True, theme=THEME, css=CSS,
                      head='<meta name="google" content="notranslate">')
