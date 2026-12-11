"""
Önceden eğitilmemiş / hafif sinir ağı referansları.

M2 - BiLSTM (sıfırdan eğitilir)
  Kaynak ve yanıt AYRI AYRI aynı gömme + iki yönlü LSTM kodlayıcısından geçer; her biri max-pooling ile tek
  vektöre (u, v) indirgenir. [u, v, |u-v|, u*v] birleştirilip MLP ile sınıflandırılır (InferSent tarzı eşleştirme).
  Sözlük: eğitim kümesindeki en sık 30.000 kelime. Kayıp: ikili çapraz entropi. Optimizer: Adam 1e-3,
  ReduceLROnPlateau. Erken durdurma (sabır 3), model seçimi doğrulama F1.

M3 - Sentence-Transformer bi-encoder
  Kaynak ve yanıt, önceden eğitilmiş ve DONDURULMUŞ all-MiniLM-L6-v2 ile ayrı ayrı vektöre çevrilir; aynı
  [u, v, |u-v|, u*v] vektörü üzerinde küçük bir MLP eğitilir. Kaynak ile yanıt hiçbir zaman birlikte
  "okunmaz" -> çapraz kodlayıcı (M5) ile farkı, çapraz dikkatin (cross-attention) katkısını ölçer (H2).
"""
import re
import time
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

from src import config
from src.data import load_split
from src.metrics import done, record

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_TOKEN = re.compile(r"\w+|[^\w\s]")


def set_seed(s: int):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def tokenize(text: str):
    return _TOKEN.findall(str(text).lower())


# ------------------------------------------------------------------
# M2 BiLSTM
# ------------------------------------------------------------------
def build_vocab(train: pd.DataFrame, size: int):
    """Sözlük yalnızca EĞİTİM kümesinden oluşturulur (veri sızıntısı önlemi)."""
    c = Counter()
    for t in pd.concat([train.source.drop_duplicates(), train.answer]):
        c.update(tokenize(t))
    vocab = {"<pad>": 0, "<unk>": 1}
    for w, _ in c.most_common(size):
        vocab[w] = len(vocab)
    return vocab


def encode_texts(texts, vocab, max_len):
    ids = np.zeros((len(texts), max_len), dtype=np.int64)
    lens = np.zeros(len(texts), dtype=np.int64)
    memo = {}
    for i, t in enumerate(texts):
        if t not in memo:
            memo[t] = [vocab.get(w, 1) for w in tokenize(t)][:max_len] or [1]
        w = memo[t]
        ids[i, :len(w)] = w
        lens[i] = len(w)
    return ids, lens


def to_tensors(df, vocab, len_src, len_ans):
    s, sl = encode_texts(df.source.tolist(), vocab, len_src)
    a, al = encode_texts(df.answer.tolist(), vocab, len_ans)
    return [torch.from_numpy(x) for x in (s, sl, a, al)] + [torch.tensor(df.label.values, dtype=torch.float32)]


class BiLSTMPair(nn.Module):
    def __init__(self, vocab_size, emb_dim=128, hidden=128, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.lstm = nn.LSTM(emb_dim, hidden, batch_first=True, bidirectional=True)   # içeride tanh / sigmoid kapılar
        self.drop = nn.Dropout(dropout)
        self.mlp = nn.Sequential(nn.Linear(hidden * 2 * 4, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 1))

    def encode(self, x, lens):
        e = self.drop(self.emb(x))
        packed = nn.utils.rnn.pack_padded_sequence(e, lens.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        return out.masked_fill((x == 0).unsqueeze(-1), -1e9).max(1)[0]          # dolgu olmayan konumlarda max-pooling

    def forward(self, s, sl, a, al):
        u, v = self.encode(s, sl), self.encode(a, al)
        return self.mlp(self.drop(torch.cat([u, v, (u - v).abs(), u * v], 1))).squeeze(1)


@torch.no_grad()
def predict_bilstm(model, T, bs=256):
    model.eval()
    out = []
    for i in range(0, len(T[0]), bs):
        out.append(torch.sigmoid(model(*[x[i:i + bs].to(DEVICE) for x in T[:4]])).cpu().numpy())
    return np.concatenate(out)


def run_bilstm(task: str, seed: int = config.SEED):
    if done("M2", f"{task}_ctrl"):
        print(f"[atlandı] M2 {task}"); return
    P = config.LSTM
    set_seed(seed); t0 = time.time()
    train, val = load_split(task, "train"), load_split(task, "val")
    ls, la = P["max_len_source"][task], P["max_len_answer"][task]
    vocab = build_vocab(train, P["vocab_size"])
    Ttr, Tva = to_tensors(train, vocab, ls, la), to_tensors(val, vocab, ls, la)
    model = BiLSTMPair(len(vocab), P["emb_dim"], P["hidden"], P["dropout"]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=P["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
    lossf = nn.BCEWithLogitsLoss()
    dl = DataLoader(TensorDataset(*Ttr), batch_size=P["batch"], shuffle=True)
    best, bad, best_state, log = -1.0, 0, None, []
    print(f"\n== M2 BiLSTM | {task} | sözlük={len(vocab)} | eğitim={len(train)} doğrulama={len(val)}")
    for ep in range(1, P["epochs"] + 1):
        model.train(); tot = 0.0
        for s, sl, a, al, y in dl:
            s, sl, a, al, y = [x.to(DEVICE) for x in (s, sl, a, al, y)]
            opt.zero_grad()
            loss = lossf(model(s, sl, a, al), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); tot += loss.item()
        pv = predict_bilstm(model, Tva)
        vloss = float(nn.functional.binary_cross_entropy(torch.tensor(pv).clamp(1e-7, 1 - 1e-7), Tva[4]))
        f1v = f1_score(val.label, (pv >= 0.5).astype(int))
        sched.step(f1v)
        log.append(dict(epoch=ep, loss=tot / len(dl), eval_loss=vloss, eval_f1=f1v, lr=opt.param_groups[0]["lr"]))
        print(f"  epoch {ep:2d} | eğitim kaybı {tot / len(dl):.4f} | doğrulama kaybı {vloss:.4f} | doğrulama F1 {f1v:.4f}")
        if f1v > best:
            best, bad = f1v, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= P["patience"]:
                print("  erken durdurma"); break
    (config.RESULTS / "logs").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_csv(config.RESULTS / "logs" / f"M2_{task}.csv", index=False)
    model.load_state_dict(best_state)
    for kind in ("test", "ctrl"):
        ev = load_split(task, kind)
        p = predict_bilstm(model, to_tensors(ev, vocab, ls, la))
        record("M2", f"{task}_{kind}", ev, (p >= 0.5).astype(int), p, seed=seed)
    _summary(f"M2_{task}", "M2", "BiLSTM (sıfırdan)", task, seed, P["lr"], f"{P['batch']}", len(train), len(val),
             len(log), int(np.argmax([r["eval_f1"] for r in log])) + 1, best, t0)


# ------------------------------------------------------------------
# M3 Sentence-Transformer bi-encoder
# ------------------------------------------------------------------
def run_biencoder(task: str, seed: int = config.SEED, epochs: int = 40, patience: int = 6):
    if done("M3", f"{task}_ctrl"):
        print(f"[atlandı] M3 {task}"); return
    from sentence_transformers import SentenceTransformer
    set_seed(seed); t0 = time.time()
    st = SentenceTransformer(config.SBERT, device=str(DEVICE))
    st.max_seq_length = 256

    def embed(texts):
        uniq = list(dict.fromkeys(texts))
        idx = {t: i for i, t in enumerate(uniq)}
        E = st.encode(uniq, batch_size=128, convert_to_numpy=True, show_progress_bar=False)
        return E[[idx[t] for t in texts]]

    def feats(df):
        u, v = embed(df.source.tolist()), embed(df.answer.tolist())
        return torch.tensor(np.hstack([u, v, np.abs(u - v), u * v]), dtype=torch.float32)

    train, val = load_split(task, "train"), load_split(task, "val")
    print(f"\n== M3 bi-encoder | {task} | {config.SBERT} (dondurulmuş) | eğitim={len(train)}")
    Xtr, Xva = feats(train).to(DEVICE), feats(val).to(DEVICE)
    ytr = torch.tensor(train.label.values, dtype=torch.float32, device=DEVICE)
    mlp = nn.Sequential(nn.Linear(Xtr.shape[1], 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 1)).to(DEVICE)
    opt = torch.optim.Adam(mlp.parameters(), lr=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    best, bad, best_state, log = -1.0, 0, None, []
    for ep in range(1, epochs + 1):
        mlp.train(); perm = torch.randperm(len(Xtr), device=DEVICE); tot = 0.0; nb = 0
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            opt.zero_grad(); loss = lossf(mlp(Xtr[b]).squeeze(1), ytr[b]); loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        mlp.eval()
        with torch.no_grad():
            lv = mlp(Xva).squeeze(1)
            pv = torch.sigmoid(lv).cpu().numpy()
            vloss = float(lossf(lv, torch.tensor(val.label.values, dtype=torch.float32, device=DEVICE)))
        f1v = f1_score(val.label, (pv >= 0.5).astype(int))
        log.append(dict(epoch=ep, loss=tot / nb, eval_loss=vloss, eval_f1=f1v))
        if f1v > best:
            best, bad = f1v, 0
            best_state = {k: v.clone() for k, v in mlp.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    print(f"  en iyi doğrulama F1 {best:.4f} ({len(log)} epoch)")
    (config.RESULTS / "logs").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_csv(config.RESULTS / "logs" / f"M3_{task}.csv", index=False)
    mlp.load_state_dict(best_state); mlp.eval()
    for kind in ("test", "ctrl"):
        ev = load_split(task, kind)
        with torch.no_grad():
            p = torch.sigmoid(mlp(feats(ev).to(DEVICE)).squeeze(1)).cpu().numpy()
        record("M3", f"{task}_{kind}", ev, (p >= 0.5).astype(int), p, seed=seed)
    _summary(f"M3_{task}", "M3", config.SBERT, task, seed, 1e-3, "256", len(train), len(val), len(log),
             int(np.argmax([r["eval_f1"] for r in log])) + 1, best, t0)
    del st; torch.cuda.empty_cache()


def _summary(tag, name, base, task, seed, lr, batch, n_train, n_val, epochs_run, best_epoch, best_val, t0):
    f = config.RESULTS / "egitim_ozeti.csv"
    row = dict(tag=tag, name=name, base_model=base, train_tasks=task, answer_only=False, seed=seed, lr=lr,
               max_len=None, batch=batch, n_train=n_train, n_val=n_val, epochs_run=epochs_run, best_epoch=best_epoch,
               best_val_f1=best_val, minutes=round((time.time() - t0) / 60, 1),
               peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1024 ** 3, 2) if torch.cuda.is_available() else 0.0)
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    pd.concat([old, pd.DataFrame([row])]).drop_duplicates("tag", keep="last").to_csv(f, index=False)
