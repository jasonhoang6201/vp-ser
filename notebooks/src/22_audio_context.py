# gpu: L4
# %% [markdown]
# # 22. Thử nghiệm: thêm ngữ cảnh audio (embedding Whisper của các câu trước)
#
# Hệ đề xuất (notebook 21) chỉ có ngữ cảnh ở nhánh text: 3 transcript trước ghép vào RoBERTa. Nhánh audio chỉ thấy câu
# hiện tại. Notebook này thêm nhánh thứ ba, **ngữ cảnh audio**: embedding encoder Whisper của K câu trước trong
# dialogue, đi qua cùng layer weight + projection với audio câu hiện tại, thêm embedding "cùng người nói / người kia",
# rồi gộp bằng attention có query là audio câu hiện tại. Ba nhánh (text, audio, ngữ cảnh audio) gộp bằng gated fusion.
#
# | Cấu hình | Text | Ngữ cảnh text | Audio | Ngữ cảnh audio | Câu hỏi |
# |---|---|---|---|---|---|
# | `asr_ctx_audio` | ASR | 3 câu | có | không | hệ đề xuất, chạy lại cùng môi trường |
# | `asr_ctx_audio_actx` | ASR | 3 câu | có | 3 câu trước | ngữ cảnh audio có giúp không |
# | `asr_ctx_audio_ashuf` | ASR | 3 câu | có | 3 câu của chỗ khác (xáo) | tăng do thông tin hay do thêm tham số |
# | `asr_ctx_audio_aself` | ASR | 3 câu | có | 3 câu trước của chính người nói | thông tin nằm ở người nói |
# | `asr_ctx_audio_aother` | ASR | 3 câu | có | 3 câu trước của người kia | hay ở người đối thoại |
# | `asr_audio_actx` | ASR | không | có | 3 câu trước | ngữ cảnh audio thay được ngữ cảnh text không |
# | `audio_only` | không | không | có | không | mốc chỉ audio |
# | `audio_actx` | không | không | có | 3 câu trước | ngữ cảnh audio khi không có text |

# %%
DATASET = "iemocap"
ASR = "whisper"
TEXT_MODEL = "roberta-large"
WHISPER = "openai/whisper-large-v3-turbo"
CTX = 3
ACTX = 3
MAX_LEN = 192
EPOCHS = 5
BATCH = 16
LR = 1e-5
HEAD_LR = 1e-4
SEED = 42
RUNS = ["asr_ctx_audio", "asr_ctx_audio_actx", "asr_ctx_audio_ashuf", "asr_ctx_audio_aself", "asr_ctx_audio_aother",
        "asr_audio_actx", "audio_only", "audio_actx"]
TEST_SESSION = 5
FOLD = "" if TEST_SESSION == 5 else f"_f{TEST_SESSION}"

# %%
import os, sys
NB_ROOT = os.environ.get("EAASR_NB", "/content/drive/MyDrive/vp-ck/notebooks")
if NB_ROOT.startswith("/content/drive"):
    from google.colab import drive
    drive.mount("/content/drive")
sys.path.insert(0, NB_ROOT)

# %%
!pip -q install -U transformers whisper-normalizer soundfile

# %%
import json, math, time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from eaasr.common import CACHE_DIR, LABELS, evaluate, get_splits, gpu_info, load_wav, ser_metrics, set_seed, stage_dataset

gpu_info()
labels = LABELS[DATASET]
lab2id = {l: i for i, l in enumerate(labels)}
man = stage_dataset(DATASET)
splits = get_splits(man, DATASET, test_session=TEST_SESSION)
allu = pd.concat([splits[s].assign(_split=s) for s in ["train", "dev", "test"]], ignore_index=True)
cache = CACHE_DIR / DATASET
asr_all = pd.read_csv(cache / f"asr_{ASR}_ft{FOLD}.csv", keep_default_na=False)
allu = allu.merge(asr_all[["id", "hyp_text"]], on="id", how="left", validate="one_to_one")
assert allu.hyp_text.notna().all()
y_all = allu.emotion.map(lab2id).values
idx = {s: np.where(allu._split.values == s)[0] for s in ["train", "dev", "test"]}
print({k: len(v) for k, v in idx.items()})

# %% [markdown]
# ## 1. Embedding audio cho mọi lượt nói
#
# Cache của notebook 21 chỉ có 5531 câu có nhãn. Ngữ cảnh đi qua mọi lượt nói (kể cả câu ngoài 4 lớp), nên tính thêm
# embedding cho các câu còn lại, cùng cách: mọi layer, layer norm từng frame, trung bình trên frame thật, 20 s đầu.

# %%
base = np.load(cache / "whisper_large_v3_turbo_layers.npz", allow_pickle=True)
extra_f = cache / "whisper_large_v3_turbo_layers_rest.npz"
known = set(base["ids"].tolist())
rest = man[~man.id.isin(known)].reset_index(drop=True)
if len(rest) and not extra_f.exists():
    from transformers import AutoFeatureExtractor, WhisperModel
    fe = AutoFeatureExtractor.from_pretrained(WHISPER)
    wm = WhisperModel.from_pretrained(WHISPER, torch_dtype=torch.float16).encoder.cuda().eval()
    paths, embs, t0 = rest.path.tolist(), [], time.time()
    with torch.no_grad():
        for s in range(0, len(paths), 16):
            wavs = [load_wav(p)[: 16000 * 20] for p in paths[s:s + 16]]
            x = fe(wavs, sampling_rate=16000, return_tensors="pt").input_features.cuda().half()
            hs = torch.stack(wm(x, output_hidden_states=True).hidden_states, 1)
            for j, w in enumerate(wavs):
                n = max(1, -(-len(w) // 320))
                embs.append(F.layer_norm(hs[j, :, :n].float(), hs.shape[-1:]).mean(1).half().cpu().numpy())
            if s % 1600 == 0:
                print(f"whisper {s}/{len(paths)} {time.time() - t0:.0f}s", flush=True)
    emb = np.stack(embs)
    assert np.isfinite(emb).all()
    np.savez(extra_f, ids=np.array(rest.id.tolist()), emb=emb)
    del wm; torch.cuda.empty_cache()
ext = np.load(extra_f, allow_pickle=True) if len(rest) else None
bank_ids = base["ids"].tolist() + (ext["ids"].tolist() if ext is not None else [])
bank = torch.tensor(np.concatenate([base["emb"]] + ([ext["emb"]] if ext is not None else [])), dtype=torch.float16).cuda()
bpos = {u: i for i, u in enumerate(bank_ids)}
assert set(man.id) <= set(bpos), "missing audio embeddings"
arow = torch.tensor([bpos[u] for u in allu.id]).cuda()
print("bank", tuple(bank.shape))

# %% [markdown]
# ## 2. Chỉ số ngữ cảnh audio
#
# Với mỗi câu có nhãn: K câu trước trong dialogue theo thời gian (mọi lượt nói), cờ cùng người nói, và mask. Người nói
# trong dialogue là chữ cái đầu của phần cuối id (`Ses01F_impro01_F000` là F).
# - `all`: K câu ngay trước; `self` / `other`: K câu gần nhất của chính người nói / người kia.
# - `shuf`: lấy chỉ số `all` của một câu khác chọn ngẫu nhiên (cố định), giữ phân bố nhưng cắt mọi liên hệ với câu hiện tại.

# %%
def spk(u):
    return u.rsplit("_", 1)[1][0]

order = man.sort_values(["dialogue_id", "start"])
prev = {m: {} for m in ["all", "self", "other"]}
for _, g in order.groupby("dialogue_id", sort=False):
    ids_ = g.id.tolist()
    for j, u in enumerate(ids_):
        before = ids_[:j]
        prev["all"][u] = before[-ACTX:]
        prev["self"][u] = [v for v in before if spk(v) == spk(u)][-ACTX:]
        prev["other"][u] = [v for v in before if spk(v) != spk(u)][-ACTX:]

def ctx_tensors(mode):
    src = "all" if mode == "shuf" else mode
    n = len(allu)
    cidx = np.zeros((n, ACTX), dtype=np.int64)
    same = np.zeros((n, ACTX), dtype=np.int64)
    mask = np.zeros((n, ACTX), dtype=bool)
    for r, u in enumerate(allu.id):
        for j, v in enumerate(prev[src][u]):
            cidx[r, j], same[r, j], mask[r, j] = bpos[v], int(spk(v) == spk(u)), True
    if mode == "shuf":
        p = np.random.RandomState(0).permutation(n)
        cidx, same, mask = cidx[p], same[p], mask[p]
    print(f"actx {mode}: mean turns {mask.sum(1).mean():.2f}, empty {(~mask.any(1)).mean() * 100:.1f}%, "
          f"same-speaker share {same[mask].mean():.2f}")
    return [torch.tensor(x).cuda() for x in (cidx, same, mask)]

CTXT = {}
def get_ctx(mode):
    if mode not in CTXT:
        CTXT[mode] = ctx_tensors(mode)
    return CTXT[mode]

# %% [markdown]
# ## 3. Input text (giống notebook 21)

# %%
from transformers import AutoConfig, AutoModel as HFAutoModel, AutoTokenizer, get_linear_schedule_with_warmup

tok = AutoTokenizer.from_pretrained(TEXT_MODEL)
tok.truncation_side = "left"

def build_inputs(ctx):
    turns = allu.hyp_text.astype(str).tolist()
    hist = [[] for _ in range(len(allu))]
    if ctx:
        full = man.merge(asr_all[["id", "hyp_text"]], on="id", how="inner", validate="one_to_one")
        full = full.assign(_t=full.hyp_text.astype(str))
        prev_of = {}
        for _, g in full.sort_values(["dialogue_id", "start"]).groupby("dialogue_id", sort=False):
            ts = g._t.tolist()
            for j, uid in enumerate(g.id):
                prev_of[uid] = ts[max(0, j - ctx):j]
        hist = [prev_of[u] for u in allu.id]
    ids = []
    for r in range(len(allu)):
        c = " ".join(hist[r])
        if c and len(tok(turns[r], add_special_tokens=False)["input_ids"]) > MAX_LEN - 8:
            c = ""
        enc = tok(c, turns[r], truncation="only_first", max_length=MAX_LEN) if c else \
              tok(turns[r], truncation=True, max_length=MAX_LEN)
        ids.append(enc["input_ids"])
    return ids

INPUTS = {}
def get_inputs(ctx):
    if ctx not in INPUTS:
        INPUTS[ctx] = build_inputs(ctx)
    return INPUTS[ctx]

# %% [markdown]
# ## 4. Model
#
# Khi không có ngữ cảnh audio, module được tạo đúng thứ tự như `TextAudio` của notebook 21, nên khởi tạo (theo seed)
# trùng với hệ đề xuất.

# %%
CONFIGS = {
    "asr_ctx_audio":        dict(ctx=CTX, text=True, actx=None),
    "asr_ctx_audio_actx":   dict(ctx=CTX, text=True, actx="all"),
    "asr_ctx_audio_ashuf":  dict(ctx=CTX, text=True, actx="shuf"),
    "asr_ctx_audio_aself":  dict(ctx=CTX, text=True, actx="self"),
    "asr_ctx_audio_aother": dict(ctx=CTX, text=True, actx="other"),
    "asr_audio_actx":       dict(ctx=0, text=True, actx="all"),
    "audio_only":           dict(ctx=0, text=False, actx=None),
    "audio_actx":           dict(ctx=0, text=False, actx="all"),
}

class TextAudioCtx(nn.Module):
    def __init__(self, n_classes, text, actx):
        super().__init__()
        self.text, self.actx = text, actx
        d = AutoConfig.from_pretrained(TEXT_MODEL).hidden_size
        L, D = bank.shape[1], bank.shape[2]
        if text:
            self.enc = HFAutoModel.from_pretrained(TEXT_MODEL)
        self.layer_w = nn.Parameter(torch.zeros(L))
        self.a_proj = nn.Sequential(nn.LayerNorm(D), nn.Dropout(0.2), nn.Linear(D, d), nn.Tanh())
        if actx:
            self.c_type = nn.Embedding(2, d)
            self.c_q = nn.Linear(d, d)
            self.c_empty = nn.Parameter(torch.zeros(d))
        self.nb = 1 + int(text) + int(bool(actx))
        if self.nb > 1:
            if text:
                self.t_norm = nn.LayerNorm(d)
            self.gate = nn.Linear(self.nb * d, self.nb)
            self.aux = nn.ModuleList([nn.Sequential(nn.Dropout(0.1), nn.Linear(d, n_classes)) for _ in range(self.nb)])
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, n_classes))

    def pool_layers(self, x):
        return (F.softmax(self.layer_w, 0)[:, None] * x.float()).sum(-2)

    def forward(self, ids, mask, a, c, cs, cm):
        ha = self.a_proj(self.pool_layers(a))
        branches = []
        if self.text:
            h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
            branches.append(self.t_norm(h))
        branches.append(ha)
        attn = None
        if self.actx:
            hc = self.a_proj(self.pool_layers(c)) + self.c_type(cs)
            s = (hc @ self.c_q(ha)[:, :, None]).squeeze(-1) / math.sqrt(hc.shape[-1])
            has = cm.any(1, keepdim=True)
            # A first turn has no context: unmask a dummy slot so softmax stays finite, then swap in c_empty.
            attn = F.softmax(s.float().masked_fill(~(cm | ~has), -1e4), -1)
            hc = torch.where(has, (attn[..., None].to(hc.dtype) * hc).sum(1), self.c_empty.to(hc.dtype))
            attn = attn * has
            branches.append(hc)
        if self.nb == 1:
            return self.head(ha), None, (), None
        g = F.softmax(self.gate(torch.cat(branches, -1)).float(), -1)
        fused = sum(g[:, i:i + 1] * b for i, b in enumerate(branches))
        return self.head(fused), g, tuple(hd(b) for hd, b in zip(self.aux, branches)), attn

def batches(rows, inputs, ctxt, bs):
    for s in range(0, len(rows), bs):
        b = rows[s:s + bs]
        L = max(len(inputs[r]) for r in b)
        ids = torch.full((len(b), L), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(b), L), dtype=torch.long)
        for i, r in enumerate(b):
            ids[i, :len(inputs[r])] = torch.tensor(inputs[r])
            mask[i, :len(inputs[r])] = 1
        bt = torch.tensor(b).cuda()
        a = bank[arow[bt]]
        if ctxt is None:
            c = cs = cm = None
        else:
            cidx, same, cmask = (x[bt] for x in ctxt)
            c, cs, cm = bank[cidx], same, cmask
        yield b, ids.cuda(), mask.cuda(), a, c, cs, cm

@torch.no_grad()
def predict(model, rows, inputs, ctxt):
    model.eval()
    probs, gates, self_mass = [], [], []
    for b, ids, mask, a, c, cs, cm in batches(rows, inputs, ctxt, 64):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, g, _, attn = model(ids, mask, a, c, cs, cm)
        probs.append(F.softmax(logits.float(), -1).cpu())
        if g is not None:
            gates.append(g.cpu())
        if attn is not None:
            has = cm.any(1)
            self_mass.append((attn * cs)[has].sum(1).cpu())
    gate = torch.cat(gates).mean(0).tolist() if gates else None
    sm = torch.cat(self_mass).mean().item() if self_mass else None
    return torch.cat(probs).numpy(), gate, sm

def ua_of(rows, prob):
    return ser_metrics([labels[i] for i in y_all[rows]], [labels[i] for i in prob.argmax(1)], labels)["ua"]

def train_one(name, seed):
    cfg = CONFIGS[name]
    set_seed(seed)
    inp = get_inputs(cfg["ctx"])
    ctxt = get_ctx(cfg["actx"]) if cfg["actx"] else None
    model = TextAudioCtx(len(labels), cfg["text"], cfg["actx"]).cuda()
    enc_p = [p for n, p in model.named_parameters() if n.startswith("enc.")]
    other = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    groups = ([{"params": enc_p, "lr": LR}] if enc_p else []) + [{"params": other, "lr": HEAD_LR}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = EPOCHS * ((len(idx["train"]) + BATCH - 1) // BATCH)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    counts = np.bincount(y_all[idx["train"]], minlength=len(labels)).clip(min=1)
    w = torch.tensor(counts.sum() / (len(labels) * counts), dtype=torch.float32).cuda()
    y = torch.tensor(y_all).cuda()
    best, hist, t0 = None, [], time.time()
    for ep in range(EPOCHS):
        model.train()
        perm = np.random.permutation(idx["train"]).tolist()
        for step, (b, ids, mask, a, c, cs, cm) in enumerate(batches(perm, inp, ctxt, BATCH)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _, aux, _ = model(ids, mask, a, c, cs, cm)
            loss = F.cross_entropy(logits.float(), y[b], weight=w)
            for x in aux:
                loss = loss + F.cross_entropy(x.float(), y[b], weight=w)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            if step % 200 == 0:
                print(f"  {name} ep{ep} step {step} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
        dev_p, _, _ = predict(model, idx["dev"].tolist(), inp, ctxt)
        test_p, gate, sm = predict(model, idx["test"].tolist(), inp, ctxt)
        dua = ua_of(idx["dev"], dev_p)
        hist.append({"epoch": ep, "dev_ua": dua, "test_ua": ua_of(idx["test"], test_p), "sec": time.time() - t0})
        print(f"  {name} ep{ep} dev UA {dua * 100:.2f} | {time.time() - t0:.0f}s", flush=True)
        if best is None or dua > best["dev_ua"]:
            best = {"dev_ua": dua, "epoch": ep, "dev_prob": dev_p, "test_prob": test_p, "gate": gate, "self_attn": sm}
    del model, opt; torch.cuda.empty_cache()
    return best, hist

# %% [markdown]
# ## 5. Chạy và lưu kết quả
#
# Kết quả ghi vào `results/iemocap/x22_<cấu hình>[_f<k>]`, tách khỏi kết quả của report.

# %%
OUT = cache / "actx"
OUT.mkdir(parents=True, exist_ok=True)
test = allu.iloc[idx["test"]].reset_index(drop=True)
summary = []
for name in RUNS:
    f = OUT / f"{name}{FOLD}_s{SEED}.npz"
    if not f.exists():
        print(f"== {name} | {time.strftime('%H:%M:%S')}", flush=True)
        best, hist = train_one(name, SEED)
        np.savez(f, test_ids=np.array(test.id.tolist()), dev_prob=best["dev_prob"], test_prob=best["test_prob"],
                 meta=json.dumps({k: best[k] for k in ["epoch", "dev_ua", "gate", "self_attn"]} | {"hist": hist}))
    z = np.load(f)
    meta = json.loads(str(z["meta"]))
    out = test.copy()
    out["hyp_emotion"] = [labels[i] for i in z["test_prob"].argmax(1)]
    m = evaluate(f"x22_{name}{FOLD}", DATASET, out.drop(columns=["hyp_text"]),
                 extra={"seed": SEED, "best_epoch": meta["epoch"], "dev_ua": meta["dev_ua"], "gate": meta["gate"],
                        "self_attn": meta["self_attn"], "config": CONFIGS[name]},
                 notes=f"Whisper-turbo-FT ASR; audio context {CONFIGS[name]['actx']} ({ACTX} turns); seed {SEED}")
    summary.append({"system": name, "UA": m["ser"]["ua"] * 100, "WA": m["ser"]["wa"] * 100, "gate": meta["gate"],
                    "self_attn": meta["self_attn"]})
    print(pd.DataFrame(summary).round(3).to_string(), flush=True)
