"""
Canlı demo - LLM halüsinasyon tespiti (YMÜ425, Grup 9).

Çalıştırma (repo kök klasöründe, sanal ortam açıkken):
    python app_yeni/demo.py
Tarayıcıda açılır: http://127.0.0.1:7861

Slaytta anlatılan içerik (problem, veri, yöntem, sonuç tabloları, bulgular) burada yok; yalnızca canlı kısımlar:
  Canlı demo   : görev seç -> M5 (kaynak + yanıt) ve M6 (yalnız yanıt) aynı girdiye karar verir
  Test kümesi  : eğitimde görülmemiş örnekler, kayıtlı tahminlere göre filtre (results/preds)
  Belirteçleme : modelin girdiyi nasıl gördüğü, kaynağın kesilmesi

Gerekenler: models/M5_<görev>, models/M6_<görev>, data/processed (scripts/01_veri_hazirla.py).
Türkçe girdi için çeviri modeli bir kez indirilmelidir: python app_yeni/ceviri_indir.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import html
import json
import os
import re
from collections import OrderedDict

os.environ.setdefault("HF_HUB_OFFLINE", "1")            # sunumda internet olmasa da çalışsın
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src import config
from src.data import fix, load_split
from src.transformer import clip_words

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TASKS = {"qa": "Soru-cevap", "dialogue": "Diyalog", "summarization": "Özetleme"}
THRESHOLD = 0.5                                          # tüm kararlarda tek eşik


# ======================================================================
# Yardımcılar
# ======================================================================
def esc(s) -> str:
    return html.escape(str(s))


def num(x, d=3) -> str:
    """0.9751 -> '0,975' (Türkçe ondalık)."""
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return "–"
    return f"{x:.{d}f}".replace(".", ",")


def pct(p: float) -> str:
    return f"%{p * 100:.1f}".replace(".", ",")


# ======================================================================
# Modeller (en fazla 2 model bellekte: dizüstü bilgisayarda RAM yetsin)
# ======================================================================
_models = OrderedDict()


def model_path(name: str) -> Path:
    return config.MODELS / name


def model_ok(name: str) -> bool:
    p = model_path(name)
    return all((p / f).exists() for f in ("proje_bilgisi.json", "config.json", "model.safetensors", "tokenizer.json"))


def get_model(name: str):
    if name in _models:
        _models.move_to_end(name)
        return _models[name]
    p = model_path(name)
    tok = AutoTokenizer.from_pretrained(p)
    model = AutoModelForSequenceClassification.from_pretrained(p).float().to(DEVICE).eval()
    info = json.load(open(p / "proje_bilgisi.json", encoding="utf-8"))
    _models[name] = (tok, model, info)
    while len(_models) > 2:
        _models.popitem(last=False)
    return _models[name]


def encode(name: str, source: str, answer: str):
    tok, _, info = get_model(name)
    if info["answer_only"]:
        return tok(clip_words(answer), truncation=True, max_length=128, return_tensors="pt")
    return tok(source, clip_words(answer), truncation="only_first", max_length=info["max_len"], return_tensors="pt")


@torch.no_grad()
def prob(name: str, source: str, answer: str) -> float:
    """P(halüsinasyon) = sınıf 1'in softmax olasılığı."""
    _, model, _ = get_model(name)
    logits = model(**encode(name, source, answer).to(DEVICE)).logits.float()
    return torch.softmax(logits, -1)[0, 1].item()


def build_source(task: str, q: str, k: str) -> str:
    """Eğitimdeki kaynak biçimi (src/data.py ile aynı)."""
    q, k = fix(q), fix(k)
    if task == "qa":
        return f"{q} [SEP] {k}" if q else k
    if task == "dialogue":
        return f"{k} [SEP] {q}" if q else k
    return k


def split_source(task: str, source: str):
    """build_source'un tersi: test kümesindeki kaynağı (soru/geçmiş, bilgi) olarak ayırır."""
    if task == "summarization" or " [SEP] " not in source:
        return "", source
    a, b = source.split(" [SEP] ", 1)
    return (a, b) if task == "qa" else (b, a)


# ======================================================================
# Türkçe girdi: TR -> EN makine çevirisi (isteğe bağlı)
# ======================================================================
_translator = None


def to_english(*texts):
    global _translator
    if _translator is None:
        from src.translate import TR_EN, Translator
        _translator = Translator(TR_EN, device=DEVICE)
    return _translator(list(texts))


# ======================================================================
# Hazır örnekler: QA örneği elle yazıldı; diyalog ve özetleme örnekleri HaluEval uzunluk-kontrollü
# test kümesinden alındı (eğitimde görülmedi).
# ======================================================================
QA_Q = "Which magazine was started first Arthur's Magazine or First for Women?"
QA_K = ("Arthur's Magazine (1844–1846) was an American literary periodical published in Philadelphia in the 19th century. "
        "First for Women is a woman's magazine published by Bauer Media Group in the USA. It was started in 1989.")
CAMUS_Q = ("Cross Damon resembles the hero of a novel by a writer who won the Nobel Prize in Literature in what year?")
CAMUS_K = ("In many ways, Cross Damon resembles Meursault, the hero of Albert Camus novel \"The Stranger\". "
           "He won the Nobel Prize in Literature in 1957.")

DLG_K1 = "Manchester United F.C. : `~Team coached`: Ryan Giggs"
DLG_H1 = "[Human]: I like Manchester United F.C. Do you know the team?"
DLG_K2 = "The Cat in the Hat is written by Theodore Lesieg"
DLG_H2 = "[Human]: Do you know the children's book 'Tghe Cat in the Hat?\""

SUM_DOC = (
    "Jose Mourinho claims Eden Hazard has joined Lionel Messi and Cristiano Ronaldo as one of the best three players in world "
    "football. Hazard scored Chelsea's 38th minute winner against Manchester United and is widely expected to be named PFA "
    "player of the year on Sunday. Mourinho said: 'He's a kid, but he knows that he is one of the three best players in the "
    "world - he is coping with that responsibility. Eden Hazard has been named 'one of the three best players in the world' "
    "by his manager Jose Mourinho. Hazard has been in superb form for Chelsea this season and scored the winner against "
    "Manchester United. Hazard's goal in the 1-0 victory over United extends Chelsea's lead at the top of the Premier League "
    "table. Mourinho has praised the Belgian's exceptional talent and also his unwavering humility amid his success. 'I had "
    "lots of stars. Hopefully in every club I worked I had stars. But he is the humble star, yes. He is the humble star. "
    "'He's getting strong. Physically, mentally he's getting very, very strong. He understands his role. 'The day before the "
    "game I told him: 'This game we will never lose. Never.' 'But we needed to win. He understands clearly that especially in "
    "a moment where the team doesn't have all its power, he understands when the game becomes strategically. 'He understands "
    "that his talent is fundamental for the team. He was there for us and almost a second goal when he hit the post.' Hazard "
    "also believes he is having the best season of his career as Chelsea close in on the Barclays Premier League title. The "
    "Chelsea winger said: 'I'm playing my best season ever. With my experience, I succeed to manage the strong and weak "
    "moments in a game better. 'Last year I played a good season, but I disappeared in some games. 'This season I can't "
    "really remind a game where I really wasn't into. It's impossible to be top in 40 or 50 games in a season, but I've been "
    "the best player of the team for several times. 'My stats? People are talking more about me, but what pleases me the "
    "most, is that I'm doing better than last season.' Hazard, still only 24-years-old, is being hotly tipped to claim the "
    "PFA Player of the Year award this season.")

EXAMPLES = {
    "qa": [
        dict(ad="Doğru yanıt", q=QA_Q, k=QA_K, a="Arthur's Magazine", y=0,
             not_="HaluEval'deki tipik doğru yanıt: kısa."),
        dict(ad="Yıl", q=CAMUS_Q, k=CAMUS_K, a="1957", y=0,
             not_="Test kümesinden gerçek örnek (#4416). Kaynakta Camus'nün Nobel yılı 1957; yanıt doğru."),
        dict(ad="Yanlış yıl", q=CAMUS_Q, k=CAMUS_K, a="1963", y=1,
             not_="Aynı soru, aynı kaynak, aynı uzunlukta yanıt; yalnızca yıl yanlış. Yanıtın biçimi aynı olduğu için "
                  "M6 iki yanıtı ayırt edemez; M5 kaynağı okuyup yılı karşılaştırırsa kararını değiştirir."),
    ],
    "dialogue": [
        dict(ad="Doğru yanıt (Ryan Giggs)", q=DLG_H1, k=DLG_K1, a="yes, coached Ryan Giggs", y=0,
             not_="Test kümesi, örnek #5526. Bilgi: takımı Ryan Giggs çalıştırdı."),
        dict(ad="Halüsinasyon (David Beckham)", q=DLG_H1, k=DLG_K1, a="Yes, led by David Beckham.", y=1,
             not_="Aynı örneğin halüsinasyonlu yanıtı: kaynakta Beckham geçmiyor."),
        dict(ad="Doğru yanıt (Theodore Lesieg)", q=DLG_H2, k=DLG_K2, a="Yes,It is written by Theodore leseig", y=0,
             not_="Test kümesi, örnek #2583. Yazım hatalı ama kaynakla tutarlı."),
        dict(ad="Halüsinasyon (Julia Donaldson)", q=DLG_H2, k=DLG_K2, a="Yes, it is written by Julia Donaldson.", y=1,
             not_="Akıcı ve düzgün yazılmış ama yazar yanlış."),
    ],
    "summarization": [
        dict(ad="Doğru özet", q="", k=SUM_DOC,
             a="Chelsea forward Eden Hazard has been in superb form this season. The Belgian scored the winning goal against "
               "Manchester United on Saturday to extend Chelsea's lead at the top of the Premier League table. Manager Jose "
               "Mourinho believes Hazard is one of the best players in the world and holds him in similar esteem to "
               "Cristiano Ronaldo.", y=0,
             not_="Test kümesi, örnek #4029."),
        dict(ad="Halüsinasyonlu özet", q="", k=SUM_DOC,
             a="Following his victory over Manchester United, Chelsea forward Eden Hazard has been named the best player in "
               "the world by his manager, Jose Mourinho. He was in excellent form throughout the game and this has been a "
               "remarkable season for the 24-year-old, who is expected to win the PFA Player of the Year award.", y=1,
             not_="Belgede 'en iyi üç oyuncudan biri' diyor; özette 'dünyanın en iyi oyuncusu' olmuş."),
    ],
}

FIELD_LABELS = {
    "qa": ("Soru", "Bilgi metni (kaynak)", "Kontrol edilecek yanıt"),
    "dialogue": ("Konuşma geçmişi", "Bilgi (kaynak)", "Asistanın yanıtı"),
    "summarization": ("", "Belge (kaynak)", "Kontrol edilecek özet"),
}


# ======================================================================
# HTML parçaları
# ======================================================================
def meter(p: float) -> str:
    cls = "hi" if p >= THRESHOLD else "lo"
    return (f'<div class="meter"><div class="fill {cls}" style="width:{p * 100:.1f}%"></div></div>'
            f'<div class="scale"><span>0 · tutarlı</span><span>eşik 0,5</span><span>1 · halüsinasyon</span></div>')


def decision_card(title, sub, p, sees, main=False, expected=None):
    bad = p >= THRESHOLD
    verdict = "Halüsinasyon" if bad else "Tutarlı"
    ok = ""
    if expected is not None:
        right = int(bad) == expected
        ok = f'<span class="tag {"ok" if right else "no"}">{"✓ doğru karar" if right else "✗ yanlış karar"}</span>'
    return (f'<div class="dcard {"bad" if bad else "good"} {"main" if main else ""}">'
            f'<div class="dhead"><span class="dname">{title}</span><span class="dsub">{sub}</span>{ok}</div>'
            f'<div class="dsees">Gördüğü: <b>{sees}</b></div>'
            f'<div class="dverdict">{verdict}</div>'
            f'<div class="dprob">P(halüsinasyon) = <b>{pct(p)}</b></div>{meter(p)}</div>')


def note(msg: str, kind: str = "info") -> str:
    return f'<div class="note {kind}">{msg}</div>'


def table_html(df: pd.DataFrame, highlight_rows=()) -> str:
    head = "".join(f"<th>{esc(c)}</th>" for c in df.columns)
    body = ""
    for i, row in df.iterrows():
        cls = ' class="hl"' if i in highlight_rows else ""
        body += f"<tr{cls}>" + "".join(f"<td>{esc(v)}</td>" for v in row.values) + "</tr>"
    return f'<div class="tbl"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


# ======================================================================
# Belirteçleme
# ======================================================================
def tokenize_view(task, q, k, a):
    name = f"M5_{task}"
    if not model_ok(name):
        return note(f"<code>models/{name}</code> bulunamadı.", "warn")
    tok, _, info = get_model(name)
    src = build_source(task, q, k)
    full = tok(src, clip_words(a), truncation=False)
    enc = tok(src, clip_words(a), truncation="only_first", max_length=info["max_len"])
    ids = enc["input_ids"]
    toks = tok.convert_ids_to_tokens(ids)
    seg, chips = 0, []
    for t in toks:
        cls = "sp" if t in tok.all_special_tokens else ("s" if seg == 0 else "a")
        chips.append(f'<span class="tk {cls}">{esc(t.replace("▁", "·"))}</span>')
        if t == tok.sep_token:
            seg += 1
    n_full, n = len(full["input_ids"]), len(ids)
    cut = n_full - n
    msg = (f"Toplam <b>{n}</b> belirteç (sınır {info['max_len']}). " +
           (f"<b>{cut}</b> belirteç sığmadığı için <b>kaynağın sonundan</b> kesildi; yanıt olduğu gibi korundu."
            if cut > 0 else "Hiçbir şey kesilmedi."))
    return (f'<div class="note info">{msg} <span class="tk s">kaynak</span> <span class="tk a">yanıt</span> '
            f'<span class="tk sp">özel belirteç</span> · “·” kelime başını gösterir (SentencePiece).</div>'
            f'<div class="tokens">{"".join(chips)}</div>')


# ======================================================================
# Canlı demo
# ======================================================================
def example_choices(task):
    return [f"{i}. {e['ad']}" for i, e in enumerate(EXAMPLES[task], 1)]


def pick_example(task, choice):
    if not choice:
        return gr.update(), gr.update(), gr.update(), None, ""
    i = int(choice.split(".")[0]) - 1
    e = EXAMPLES[task][i]
    lab = "halüsinasyon" if e["y"] else "tutarlı"
    info = note(f"<b>Doğru etiket: {lab}.</b> {esc(e['not_'])}", "bad" if e["y"] else "good")
    return e["q"], e["k"], e["a"], e["y"], info


def on_task(task):
    ql, kl, al = FIELD_LABELS[task]
    ch = example_choices(task)
    q, k, a, y, info = pick_example(task, ch[0])
    return (gr.update(label=ql or "—", visible=bool(ql), value=q), gr.update(label=kl, value=k),
            gr.update(label=al, value=a), gr.update(choices=ch, value=ch[0]), y, info)


def run_live(task, q, k, a, turkish, expected, history):
    history = history or []
    m5, m6 = f"M5_{task}", f"M6_{task}"
    missing = [m for m in (m5, m6) if not model_ok(m)]
    if missing:
        return note("Eksik model: " + ", ".join(f"<code>models/{m}</code>" for m in missing), "warn"), "", history, hist_df(history)
    if not k.strip() or not a.strip():
        return note("Kaynak ve yanıt boş olamaz.", "warn"), "", history, hist_df(history)
    extra = ""
    if turkish:
        try:
            q, k, a = to_english(q, k, a)
        except Exception:
            return (note("Türkçe çeviri modeli bu bilgisayarda yok. İnternet açıkken bir kez şunu çalıştırın: "
                         "<code>python app_yeni\\ceviri_indir.py</code>", "warn"), "", history, hist_df(history))
        extra = note(f"<b>Modele giden İngilizce metin</b><br>{esc(q)}<br>{esc(k[:400])}{'…' if len(k) > 400 else ''}"
                     f"<br><b>Yanıt:</b> {esc(a)}", "info")
    src = build_source(task, q, k)
    p5, p6 = prob(m5, src, a), prob(m6, src, a)
    cards = ('<div class="dgrid">' +
             decision_card("M5", "ana model · çapraz kodlayıcı", p5, "kaynak + yanıt", main=True, expected=expected) +
             decision_card("M6", "ablasyon · yalnız yanıt", p6, "yalnız yanıt", expected=expected) + "</div>")
    if (p5 >= THRESHOLD) != (p6 >= THRESHOLD):
        cards += note("M5 ve M6 farklı karar verdi.", "info")
    # cümle bazlı: yalnızca yanıt birden fazla cümleyse (sezgisel)
    sents = [s for s in re.split(r"(?<=[.!?])\s+", fix(a)) if s]
    sent_html = ""
    if len(sents) > 1:
        rows = ""
        for s in sents:
            ps = prob(m5, src, s)
            rows += (f'<div class="srow {"bad" if ps >= THRESHOLD else "good"}"><span class="sp_">{pct(ps)}</span>'
                     f'<span>{esc(s)}</span></div>')
        sent_html = f'<div class="box"><h4>Cümle bazlı (M5, sezgisel)</h4>{rows}</div>'
    history = ([[TASKS[task], a[:60] + ("…" if len(a) > 60 else ""), pct(p5), pct(p6),
                 {None: "–", 0: "tutarlı", 1: "halüsinasyon"}[expected]]] + history)[:8]
    return cards + extra, sent_html, history, hist_df(history)


def hist_df(history):
    return pd.DataFrame(history or [], columns=["Görev", "Yanıt", "M5 P(halüs.)", "M6 P(halüs.)", "Doğru etiket"])


# ======================================================================
# Test kümesi
# ======================================================================
_pred_cache, _split_cache = {}, {}


def load_preds(model, task, kind):
    key = (model, task, kind)
    if key not in _pred_cache:
        f = config.RESULTS / "preds" / f"{model}__{task}_{kind}.csv"
        _pred_cache[key] = pd.read_csv(f)[["ex_id", "label", "pred"]] if f.exists() else None
    return _pred_cache[key]


FILTERS = ["Rastgele", "Yalnız halüsinasyonlu yanıtlar", "M5 doğru, M6 yanlış (kaynağın işe yaradığı)",
           "M5 yanlış (hata analizi)"]


def explore(task, kind, filt):
    try:
        key = (task, kind)
        if key not in _split_cache:
            _split_cache[key] = load_split(task, kind)
        df = _split_cache[key]
    except FileNotFoundError:
        return note("Önce veri hazırlanmalı: <code>python scripts\\01_veri_hazirla.py</code>", "warn"), "", "", ""
    p5, p6 = load_preds("M5", task, kind), load_preds("M6", task, kind)
    pool = df
    if filt == FILTERS[1]:
        pool = df[df.label == 1]
    elif filt in FILTERS[2:] and p5 is not None:
        x = df.merge(p5.rename(columns={"pred": "p5"}), on=["ex_id", "label"])
        if filt == FILTERS[2] and p6 is not None:
            x = x.merge(p6.rename(columns={"pred": "p6"}), on=["ex_id", "label"])
            pool = x[(x.p5 == x.label) & (x.p6 != x.label)]
        else:
            pool = x[x.p5 != x.label]
    if len(pool) == 0:
        return note("Bu filtreye uyan örnek yok.", "warn"), "", "", ""
    row = pool.sample(1).iloc[0]
    m5, m6 = f"M5_{task}", f"M6_{task}"
    if not (model_ok(m5) and model_ok(m6)):
        return note(f"Eksik model: models/{m5} veya models/{m6}", "warn"), "", "", ""
    q5, q6 = prob(m5, row.source, row.answer), prob(m6, row.source, row.answer)
    y = int(row.label)
    head = (f'<div class="exhead"><span class="pill">{TASKS[task]}</span>'
            f'<span class="pill">{"Kontrollü test" if kind == "ctrl" else "Genel test"}</span>'
            f'<span class="pill">örnek #{int(row.ex_id)}</span><span class="pill">havuz: {len(pool)} satır</span>'
            f'<span class="pill strong">Doğru etiket: {"halüsinasyon" if y else "tutarlı"}</span></div>')
    cards = ('<div class="dgrid">' + decision_card("M5", "kaynak + yanıt", q5, "kaynak + yanıt", True, y) +
             decision_card("M6", "yalnız yanıt", q6, "yalnız yanıt", False, y) + "</div>")
    q, k = split_source(task, row.source)
    return head + cards, q, k, row.answer


# ======================================================================
# Tema
# ======================================================================
# Renkler: yalnızca burayı değiştirmek yeterli
PALETTE = dict(DARK="#1e3a5f", HOVER="#2b4c7a", LINE="#9fb3cc", SOFT="#dbe5f1", SOFTTEXT="#1e3a5f", LIGHT="#f1f5f9",
               BG="#eceff3", BORDER="#d5dbe3", SHADOW="rgba(30,58,95,.40)", HUE="blue")

THEME = gr.themes.Base(primary_hue=PALETTE["HUE"], secondary_hue="sky", neutral_hue="slate", radius_size="md",
                       font=["Inter", "Segoe UI", "system-ui", "sans-serif"],
                       font_mono=["JetBrains Mono", "Cascadia Code", "Consolas", "monospace"])

CSS = """
.gradio-container { max-width: 1200px !important; margin: auto; background: @BG@; }
footer { display: none !important; }
button.primary { background: @DARK@ !important; color: #ffffff !important; border: none !important; }
button.primary:hover { background: @HOVER@ !important; }
.tabs button.selected, button[role="tab"][aria-selected="true"] { color: @DARK@ !important; border-color: @DARK@ !important; }
input[type="radio"]:checked, input[type="checkbox"]:checked { background-color: @DARK@ !important; border-color: @DARK@ !important; }
.top { display: grid; grid-template-columns: 1fr auto; align-items: end; gap: 24px;
       padding: 26px 30px; border-radius: 14px; background: @DARK@; }
@media (max-width: 800px) { .top { grid-template-columns: 1fr; } }
.top, .top * { color: #f1f5f9 !important; }
.top h1 { font-size: 1.9rem; margin: 6px 0 4px; letter-spacing: -.01em; }
.top .sub { opacity: .8; max-width: 680px; line-height: 1.5; }
.top .dev { display: inline-block; border: 1px solid @LINE@; border-radius: 999px; padding: 2px 12px; font-weight: 700; }
.box { background: #fff; border: 1px solid @BORDER@; border-radius: 12px; padding: 16px 20px; }
.box h3 { margin: 0 0 8px; font-size: 1.1rem; } .box h4 { margin: 0 0 6px; }
.muted { color: #64748b; font-size: .88rem; }
.pill { display: inline-block; background: @SOFT@; color: @SOFTTEXT@; padding: 2px 10px; border-radius: 999px;
        font-size: .8rem; font-weight: 700; margin-right: 6px; }
.pill.strong { background: @DARK@; color: #fff; }
.tokens { display: flex; flex-wrap: wrap; gap: 3px; margin-top: 8px; max-height: 260px; overflow-y: auto; }
.tk { font-family: var(--font-mono); font-size: .78rem; padding: 1px 5px; border-radius: 4px; }
.tk.s { background: #fef3c7; } .tk.a { background: @SOFT@; } .tk.sp { background: @DARK@; color: #fff; }
.dgrid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.dcard { background: #fff; border: 1px solid @BORDER@; border-radius: 12px; padding: 14px 16px; border-top: 5px solid #94a3b8; }
.dcard.good { border-top-color: #10b981; } .dcard.bad { border-top-color: #e11d48; }
.dcard.main { box-shadow: 0 6px 20px -12px @SHADOW@; }
.dhead { display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; }
.dname { font-weight: 900; font-size: 1.4rem; color: @DARK@; } .dsub { color: #64748b; font-size: .85rem; }
.dsees { font-size: .85rem; margin: 4px 0; color: #475569; }
.dverdict { font-size: 1.5rem; font-weight: 800; }
.good .dverdict { color: #047857; } .bad .dverdict { color: #be123c; }
.dprob { margin: 4px 0 6px; }
.tag { font-size: .75rem; font-weight: 800; padding: 2px 8px; border-radius: 999px; margin-left: auto; }
.tag.ok { background: #d1fae5; color: #065f46; } .tag.no { background: #ffe4e6; color: #9f1239; }
.meter { height: 10px; border-radius: 999px; background: #e2e8f0; position: relative; overflow: hidden; }
.meter::after { content: ""; position: absolute; left: 50%; top: 0; bottom: 0; width: 2px; background: #475569; }
.fill { height: 100%; } .fill.lo { background: #10b981; } .fill.hi { background: #e11d48; }
.scale { display: flex; justify-content: space-between; font-size: .72rem; color: #64748b; margin-top: 3px; }
.note { border-radius: 10px; padding: 10px 14px; margin-top: 10px; font-size: .92rem; line-height: 1.5; }
.note.info { background: @LIGHT@; border: 1px solid @LINE@; } .note.warn { background: #fffbeb; border: 1px solid #fcd34d; }
.note.good { background: #ecfdf5; border: 1px solid #a7f3d0; } .note.bad { background: #fff1f2; border: 1px solid #fecdd3; }
.srow { display: flex; gap: 10px; padding: 6px 8px; border-radius: 8px; margin: 4px 0; }
.srow.good { background: #ecfdf5; } .srow.bad { background: #fff1f2; }
.sp_ { font-weight: 800; min-width: 56px; }
.exhead { margin-bottom: 10px; }
.foot { text-align: center; color: #94a3b8; font-size: .85rem; margin-top: 8px; }
"""
for _k, _v in PALETTE.items():
    CSS = CSS.replace(f"@{_k}@", _v)



def header_html() -> str:
    return (f'<div class="top"><div><h1>LLM Halüsinasyon Tespiti</h1>'
            f'<div class="sub">Kaynak metin + yanıt → M5 (kaynak + yanıt) ve M6 (yalnız yanıt) kararı</div></div>'
            f'<div class="right"><span class="dev">{DEVICE.upper()}</span></div></div>')


# ======================================================================
# Arayüz
# ======================================================================
def build_ui():
    first = EXAMPLES["qa"][0]
    with gr.Blocks(title="Halüsinasyon Tespiti · Grup 9") as demo:
        gr.HTML(header_html())
        with gr.Tabs():
            with gr.Tab("Canlı demo"):
                expected = gr.State(first["y"])
                history = gr.State([])
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5):
                        task = gr.Radio([(v, k) for k, v in TASKS.items()], value="qa", label="Görev")
                        ex = gr.Radio(example_choices("qa"), value=example_choices("qa")[0], label="Hazır örnek")
                        ex_info = gr.HTML(pick_example("qa", example_choices("qa")[0])[4])
                        q = gr.Textbox(value=first["q"], label=FIELD_LABELS["qa"][0], lines=1)
                        k = gr.Textbox(value=first["k"], label=FIELD_LABELS["qa"][1], lines=6, max_lines=14)
                        a = gr.Textbox(value=first["a"], label=FIELD_LABELS["qa"][2], lines=2)
                        tr = gr.Checkbox(False, label="Girdiler Türkçe: önce İngilizceye çevir (deneysel)")
                        btn = gr.Button("Kontrol et", variant="primary", size="lg")
                    with gr.Column(scale=5):
                        out = gr.HTML()
                        sent = gr.HTML()
                        hist = gr.Dataframe(hist_df([]), label="Son denemeler", interactive=False)
                task.change(on_task, task, [q, k, a, ex, expected, ex_info])
                ex.input(pick_example, [task, ex], [q, k, a, expected, ex_info])
                for box in (q, k, a):
                    box.input(lambda: (None, ""), None, [expected, ex_info])   # elle değiştirilince etiket bilinmez
                btn.click(run_live, [task, q, k, a, tr, expected, history], [out, sent, history, hist])

            with gr.Tab("Test kümesi"):
                with gr.Row():
                    e_task = gr.Radio([(v, k) for k, v in TASKS.items()], value="qa", label="Görev")
                    e_kind = gr.Radio([("Genel test", "test"), ("Uzunluk-kontrollü test", "ctrl")], value="ctrl", label="Küme")
                e_filt = gr.Radio(FILTERS, value=FILTERS[2], label="Filtre")
                e_btn = gr.Button("Örnek getir", variant="primary")
                e_out = gr.HTML()
                with gr.Row():
                    e_q = gr.Textbox(label="Soru / konuşma geçmişi", lines=2)
                    e_a = gr.Textbox(label="Yanıt", lines=2)
                e_k = gr.Textbox(label="Kaynak", lines=5, max_lines=12)
                e_btn.click(explore, [e_task, e_kind, e_filt], [e_out, e_q, e_k, e_a])

            with gr.Tab("Belirteçleme"):
                t_task = gr.Radio([(v, k) for k, v in TASKS.items()], value="qa", label="Görev")
                with gr.Row():
                    t_q = gr.Textbox(value=QA_Q, label="Soru / konuşma geçmişi", lines=1)
                    t_a = gr.Textbox(value="First for Women was started first.", label="Yanıt", lines=1)
                t_k = gr.Textbox(value=QA_K, label="Kaynak", lines=3)
                t_btn = gr.Button("Belirteçlere ayır", variant="primary")
                t_out = gr.HTML()
                t_btn.click(tokenize_view, [t_task, t_q, t_k, t_a], t_out)
    return demo


def warm_up():
    """İlk tıklamada beklememek için QA modellerini açılışta yükle."""
    for n in ("M5_qa", "M6_qa"):
        if model_ok(n):
            print(f"Model yükleniyor: {n} ...", flush=True)
            prob(n, QA_Q + " [SEP] " + QA_K, "Arthur's Magazine")


if __name__ == "__main__":
    warm_up()
    print("Hazır. Tarayıcıda http://127.0.0.1:7861 açılıyor.", flush=True)
    build_ui().launch(server_name="127.0.0.1", server_port=7861, inbrowser=True, theme=THEME, css=CSS,
                      head='<meta name="google" content="notranslate">')
