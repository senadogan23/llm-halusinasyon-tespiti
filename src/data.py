"""
Veri hazırlama: HaluEval QA / diyalog / özetleme -> (kaynak, yanıt, etiket) çiftleri.

Adımlar
  1. İndirme           : resmî HaluEval deposundan (bir kez; sonra diskten okunur)
  2. Çift oluşturma    : her örnekten iki satır -> doğru yanıt (0) ve halüsinasyonlu yanıt (1)
  3. Temizleme         : boşluk düzeltme, boş / çelişkili / tekrarlı çiftlerin çıkarılması
  4. Grup bazlı bölme  : aynı kaynak metni paylaşan örnekler hep aynı kümede (veri sızıntısı önlemi)
  5. Kontrollü küme    : testten, doğru ve halüsinasyonlu yanıtı uzunlukça yakın olan eşler

Etiket: 0 = yanıt kaynak tarafından destekleniyor, 1 = halüsinasyon.
"""
import json
import re

import pandas as pd
import requests
from sklearn.model_selection import GroupShuffleSplit

from src import config

# Her görevin HaluEval dosyasındaki alan adları ve "kaynak" metninin nasıl kurulduğu.
#  - QA       : kaynak = soru + bilgi paragrafı   (soru olmadan "yes" gibi bir yanıt anlamsız kalır)
#  - Diyalog  : kaynak = bilgi + diyalog geçmişi
#  - Özetleme : kaynak = özetlenen belge
# "group" alanı bölmede kullanılır: aynı bilgi metni / belge tek bir kümede kalmalıdır.
SPEC = {
    "qa": dict(good="right_answer", bad="hallucinated_answer",
               source=lambda r: f"{fix(r['question'])} [SEP] {fix(r['knowledge'])}",
               group=lambda r: fix(r["knowledge"])),
    "dialogue": dict(good="right_response", bad="hallucinated_response",
                     source=lambda r: f"{fix(r['knowledge'])} [SEP] {fix(r['dialogue_history'])}",
                     group=lambda r: fix(r["knowledge"])),
    "summarization": dict(good="right_summary", bad="hallucinated_summary",
                          source=lambda r: fix(r["document"]),
                          group=lambda r: fix(r["document"])),
}

# HaluEval'de bazı cümleler boşluksuz birleşmiş: "...19th century.First for Women..."
# Küçük harf/rakam + nokta/?/! hemen ardından büyük harf geliyorsa araya boşluk koyulur.
# ("U.S.A" gibi kısaltmalar etkilenmez: noktadan önce büyük harf var.)
_GLUED = re.compile(r"(?<=[a-z0-9][.!?])(?=[A-Z])")


def fix(text) -> str:
    """Boşlukları normalleştir ve yapışık cümleleri ayır."""
    text = re.sub(r"\s+", " ", str(text)).strip()
    return _GLUED.sub(" ", text)


def word_count(text) -> int:
    return len(str(text).split())


# ------------------------------------------------------------------
# 1. İndirme
# ------------------------------------------------------------------
def download(task: str) -> list[dict]:
    """HaluEval dosyasını indirir (yoksa) ve satır listesi olarak döndürür (JSON Lines)."""
    path = config.DATA_RAW / f"{task}_data.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"İndiriliyor: {task} ...")
        r = requests.get(config.HALUEVAL_URL.format(task=task), timeout=300)
        r.raise_for_status()
        path.write_bytes(r.content)
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ------------------------------------------------------------------
# 2-3. Çift oluşturma ve temizleme
# ------------------------------------------------------------------
def build_pairs(task: str) -> tuple[pd.DataFrame, dict]:
    """Bir görevin tüm örneklerini (kaynak, yanıt, etiket) satırlarına çevirir ve temizler."""
    spec, raw = SPEC[task], download(task)
    n_glued = 0
    rows = []
    for ex_id, r in enumerate(raw):
        src = spec["source"](r)
        n_glued += sum(len(_GLUED.findall(re.sub(r"\s+", " ", v))) for v in r.values() if isinstance(v, str))
        grp = spec["group"](r)
        rows.append(dict(task=task, ex_id=ex_id, group=grp, source=src, answer=fix(r[spec["good"]]), label=0))
        rows.append(dict(task=task, ex_id=ex_id, group=grp, source=src, answer=fix(r[spec["bad"]]), label=1))
    df = pd.DataFrame(rows)

    stats = dict(task=task, ham_ornek=len(raw), ham_satir=len(df), duzeltilen_yapisik_cumle=n_glued)
    # boş kaynak ya da yanıt
    empty = (df.answer.str.len() == 0) | (df.source.str.len() == 0)
    stats["bos"] = int(empty.sum()); df = df[~empty]
    # aynı (kaynak, yanıt) iki farklı etiketle -> hangisinin doğru olduğu belirsiz, ikisi de çıkarılır
    conflict = df.groupby(["source", "answer"]).label.transform("nunique") > 1
    stats["celiskili"] = int(conflict.sum()); df = df[~conflict]
    # birebir tekrar eden (kaynak, yanıt) çiftleri
    dup = df.duplicated(["source", "answer"])
    stats["tekrar"] = int(dup.sum()); df = df[~dup]

    df = df.copy()
    df["alen"] = df.answer.map(word_count)          # yanıt uzunluğu (kelime)
    stats["temiz_satir"] = len(df)
    return df.reset_index(drop=True), stats


# ------------------------------------------------------------------
# 4. Grup bazlı bölme
# ------------------------------------------------------------------
def split_task(df: pd.DataFrame, seed: int = config.SEED):
    """%70/%15/%15 grup bazlı bölme. Aynı kaynak grubu iki kümede birden bulunamaz."""
    train_frac, val_frac, test_frac = config.SPLIT
    gid = pd.factorize(df.group)[0]

    gss = GroupShuffleSplit(n_splits=1, train_size=train_frac, random_state=seed)
    tr_i, rest_i = next(gss.split(df, groups=gid))
    rest = df.iloc[rest_i]
    gss2 = GroupShuffleSplit(n_splits=1, train_size=val_frac / (val_frac + test_frac), random_state=seed)
    va_i, te_i = next(gss2.split(rest, groups=gid[rest_i]))
    train, val, test = df.iloc[tr_i], rest.iloc[va_i], rest.iloc[te_i]

    # Sızıntı kontrolü: hiçbir kaynak grubu ve hiçbir örnek iki kümede birden olmamalı
    for a, b, name in [(train, val, "eğitim-doğrulama"), (train, test, "eğitim-test"), (val, test, "doğrulama-test")]:
        assert not set(a.group) & set(b.group), f"Veri sızıntısı (ortak kaynak): {name}"
        assert not set(a.ex_id) & set(b.ex_id), f"Veri sızıntısı (ortak örnek): {name}"
    return [x.reset_index(drop=True) for x in (train, val, test)]


# ------------------------------------------------------------------
# 5. Uzunluk-kontrollü test alt kümesi
# ------------------------------------------------------------------
def controlled_subset(test: pd.DataFrame, max_diff: int = config.CTRL_MAX_DIFF) -> pd.DataFrame:
    """Doğru ve halüsinasyonlu yanıtı arasındaki uzunluk farkı <= max_diff kelime olan örnekler.
    Her örnek iki satırıyla (0 ve 1) birlikte alınır -> sınıflar yine tam dengeli."""
    p = test.pivot_table(index="ex_id", columns="label", values="alen", aggfunc="first").dropna()
    keep = p.index[(p[1] - p[0]).abs() <= max_diff]
    return test[test.ex_id.isin(keep)].reset_index(drop=True)


# ------------------------------------------------------------------
# Kaydetme / okuma
# ------------------------------------------------------------------
KINDS = ("train", "val", "test", "ctrl")


def save_split(task: str, parts: dict) -> None:
    config.DATA_PROC.mkdir(parents=True, exist_ok=True)
    for kind, df in parts.items():
        df.to_parquet(config.DATA_PROC / f"{task}_{kind}.parquet", index=False)


def load_split(task: str, kind: str) -> pd.DataFrame:
    """Örn. load_split('qa', 'train'). Önce scripts/01_veri_hazirla.py çalıştırılmış olmalı."""
    path = config.DATA_PROC / f"{task}_{kind}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} yok. Önce: python scripts/01_veri_hazirla.py")
    return pd.read_parquet(path)
