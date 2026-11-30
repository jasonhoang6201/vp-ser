"""Proposed system and ablation on one IEMOCAP fold.

Text branch: RoBERTa-large fine-tuned on ASR transcripts, with the 3 previous dialogue turns as context.
Audio branch: frozen Whisper large-v3-turbo encoder (all layers, learned layer weights) or WavLM-large.
The branches are combined by gated fusion. Class-weighted cross-entropy, epoch picked on dev UA.

  config         text          context  audio   role in the report
  asr_ctx_audio  ASR           3 turns  yes     full system
  asr_ctx        ASR           3 turns  no      without audio
  asr_audio      ASR           none     yes     without context
  audio_only     none          none     yes     without text
  gt_ctx         ground truth  3 turns  no      ground-truth text, no audio
  gt_ctx_audio   ground truth  3 turns  yes     ground-truth text, full system

Result names replace "audio" with the encoder name, and Whisper-FT transcripts add a "w" prefix:
asr_ctx_audio with the defaults is stored as results/iemocap/combined_wasr_ctx_whisper_turbo<fold>/.

  python 04_ser_combined.py --test-session 5                                    # 6 configs above
  python 04_ser_combined.py --test-session 5 --audio wavlm --runs asr_ctx_audio      # WavLM encoder
  python 04_ser_combined.py --test-session 5 --asr sensevoice --runs asr_ctx_audio   # SenseVoice-FT text
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, get_token
from safetensors.torch import save_file
from transformers import (AutoConfig, AutoFeatureExtractor, AutoModel as HFAutoModel, AutoTokenizer, WavLMModel,
                          WhisperModel, get_linear_schedule_with_warmup)

from eaasr.common import (CACHE_DIR, CKPT_DIR, LABELS, evaluate, fold_suffix, get_splits, gpu_info, load_wav,
                          ser_metrics, set_seed, stage_dataset)

ALL_RUNS = ["asr_ctx_audio", "asr_ctx", "asr_audio", "audio_only", "gt_ctx", "gt_ctx_audio"]
ap = argparse.ArgumentParser()
ap.add_argument("--test-session", type=int, default=5, choices=[1, 2, 3, 4, 5])
ap.add_argument("--asr", default="whisper", choices=["whisper", "sensevoice"],
                help="transcript source: 03_asr_whisper.py or 02_transcribe_sensevoice.py")
ap.add_argument("--audio", default="whisper_turbo", choices=["whisper_turbo", "wavlm"])
ap.add_argument("--runs", nargs="+", default=ALL_RUNS, choices=ALL_RUNS)
ap.add_argument("--epochs", type=int, default=5)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=1e-5, help="RoBERTa encoder")
ap.add_argument("--head-lr", type=float, default=1e-4, help="audio projection, gate and heads")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--push-hub", metavar="REPO_ID",
                help="also upload the full-system weights to <REPO_ID>/fold_s<k>/ser (private repo, needs hf login)")
args = ap.parse_args()
assert not args.push_hub or "asr_ctx_audio" in args.runs, "--push-hub uploads the asr_ctx_audio weights"

DATASET = "iemocap"
ASR = args.asr
TEXT_MODEL = "roberta-large"
AUDIO = args.audio
WAVLM = "microsoft/wavlm-large"
WHISPER = "openai/whisper-large-v3-turbo"
CTX = 3
MAX_LEN = 192
EPOCHS, BATCH, LR, HEAD_LR, SEED = args.epochs, args.batch, args.lr, args.head_lr, args.seed
RUNS = args.runs
TEST_SESSION = args.test_session
FOLD = fold_suffix(TEST_SESSION)

gpu_info()
labels = LABELS[DATASET]
lab2id = {l: i for i, l in enumerate(labels)}
man = stage_dataset(DATASET)
splits = get_splits(man, DATASET, test_session=TEST_SESSION)
allu = pd.concat([splits[s].assign(_split=s) for s in ["train", "dev", "test"]], ignore_index=True)
cache = CACHE_DIR / DATASET
# Transcripts must come from the ASR fine-tuned without this fold's test session.
ASR_NAME = {"sensevoice": "SenseVoice-FT", "whisper": "Whisper-turbo-FT"}[ASR]
asr_all = pd.read_csv(cache / f"asr_{ASR}_ft{FOLD}.csv", keep_default_na=False)
allu = allu.merge(asr_all[["id", "hyp_text"]], on="id", how="left", validate="one_to_one")
assert allu.hyp_text.notna().all(), f"missing {ASR_NAME} transcripts"
y_all = allu.emotion.map(lab2id).values
idx = {s: np.where(allu._split.values == s)[0] for s in ["train", "dev", "test"]}
print({k: len(v) for k, v in idx.items()})

# Audio embeddings: time-mean of every encoder layer, computed once and shared by all folds and configs.
ecache = cache / {"wavlm": "wavlm_large_layers.npz", "whisper_turbo": "whisper_large_v3_turbo_layers.npz"}[AUDIO]
if AUDIO == "whisper_turbo" and not ecache.exists():
    fe = AutoFeatureExtractor.from_pretrained(WHISPER)
    wm = WhisperModel.from_pretrained(WHISPER, torch_dtype=torch.float16).encoder.cuda().eval()
    paths, embs, t0 = allu.path.tolist(), [], time.time()
    with torch.no_grad():
        for s in range(0, len(paths), 16):
            wavs = [load_wav(p)[: 16000 * 20] for p in paths[s:s + 16]]
            x = fe(wavs, sampling_rate=16000, return_tensors="pt").input_features.cuda().half()
            hs = torch.stack(wm(x, output_hidden_states=True).hidden_states, 1)
            for j, w in enumerate(wavs):
                # Input is padded to 30 s: pool real frames only (320 samples per encoder frame).
                n = max(1, -(-len(w) // 320))
                embs.append(F.layer_norm(hs[j, :, :n].float(), hs.shape[-1:]).mean(1).half().cpu().numpy())
            if s % 1600 == 0:
                print(f"whisper {s}/{len(paths)} {time.time() - t0:.0f}s", flush=True)
    emb = np.stack(embs)
    assert np.isfinite(emb).all(), "fp16 overflow in Whisper hidden states"
    np.savez(ecache, ids=np.array(allu.id.tolist()), emb=emb)
    del wm
    torch.cuda.empty_cache()
if AUDIO == "wavlm" and not ecache.exists():
    fe = AutoFeatureExtractor.from_pretrained(WAVLM)
    wl = WavLMModel.from_pretrained(WAVLM, torch_dtype=torch.float16).cuda().eval()
    embs, t0 = [], time.time()
    with torch.no_grad():
        for i, p in enumerate(allu.path):
            # 20 s cap keeps attention memory bounded; few utterances are longer.
            wav = load_wav(p)[: 16000 * 20]
            x = fe(wav, sampling_rate=16000, return_tensors="pt").input_values.cuda().half()
            hs = wl(x, output_hidden_states=True).hidden_states
            # Per-frame layer norm before pooling: raw layer scales differ by orders of magnitude.
            embs.append(torch.stack([F.layer_norm(h[0].float(), h.shape[-1:]).mean(0) for h in hs]).half().cpu().numpy())
            if i % 2000 == 0:
                print(f"wavlm {i}/{len(allu)} {time.time() - t0:.0f}s", flush=True)
    np.savez(ecache, ids=np.array(allu.id.tolist()), emb=np.stack(embs))
    del wl
    torch.cuda.empty_cache()
z = np.load(ecache, allow_pickle=True)
# The cache is shared across folds, whose row order differs, so align by id.
pos = {u: i for i, u in enumerate(z["ids"])}
audio_all = torch.tensor(z["emb"][[pos[u] for u in allu.id]], dtype=torch.float32)
print(AUDIO, tuple(audio_all.shape))

tok = AutoTokenizer.from_pretrained(TEXT_MODEL)
# Input is the pair (context, current turn); cutting from the left keeps the most recent context.
tok.truncation_side = "left"


def build_inputs(source, ctx):
    text = allu.text if source == "gt" else allu.hyp_text
    # Speaker ids are per session and the test session's speakers never appear in train,
    # so a name prefix would carry no information.
    turns = text.astype(str).tolist()
    hist = [[] for _ in range(len(allu))]
    if ctx:
        assert "start" in man.columns, "context needs the official release (timestamps)"
        # Context runs over every turn of the dialogue, labeled or not, in time order: skipping the
        # unlabeled half of IEMOCAP would glue together turns that were not adjacent.
        full = man.merge(asr_all[["id", "hyp_text"]], on="id", how="inner", validate="one_to_one")
        full = full.assign(_t=(full.text if source == "gt" else full.hyp_text).astype(str))
        prev_of = {}
        for _, g in full.sort_values(["dialogue_id", "start"]).groupby("dialogue_id", sort=False):
            ts = g._t.tolist()
            for j, uid in enumerate(g.id):
                prev_of[uid] = ts[max(0, j - ctx):j]
        hist = [prev_of[u] for u in allu.id]
    ids = []
    for r in range(len(allu)):
        c = " ".join(hist[r])
        # Whisper sometimes loops ("ha ha ha ..." for 400+ words); a turn that alone fills MAX_LEN leaves no room
        # for context, and only_first truncation then raises instead of cutting the turn.
        if c and len(tok(turns[r], add_special_tokens=False)["input_ids"]) > MAX_LEN - 8:
            c = ""
        enc = tok(c, turns[r], truncation="only_first", max_length=MAX_LEN) if c else \
              tok(turns[r], truncation=True, max_length=MAX_LEN)
        ids.append(enc["input_ids"])
    return ids


INPUTS = {}


def get_inputs(source, ctx):
    key = (source, ctx)
    if key not in INPUTS:
        INPUTS[key] = build_inputs(source, ctx)
        lens = np.array([len(x) for x in INPUTS[key]])
        print(f"inputs {source} ctx={ctx}: mean len {lens.mean():.0f}, max {lens.max()}, "
              f"truncated {(lens >= MAX_LEN).mean() * 100:.1f}%")
    return INPUTS[key]


CONFIGS = {
    "asr_ctx_audio": dict(train="asr", eval="asr", ctx=CTX, audio=True, text=True),
    "asr_ctx":       dict(train="asr", eval="asr", ctx=CTX, audio=False, text=True),
    "asr_audio":     dict(train="asr", eval="asr", ctx=0, audio=True, text=True),
    "audio_only":    dict(train="asr", eval="asr", ctx=0, audio=True, text=False),
    "gt_ctx":        dict(train="gt", eval="gt", ctx=CTX, audio=False, text=True),
    "gt_ctx_audio":  dict(train="gt", eval="gt", ctx=CTX, audio=True, text=True),
}


class TextAudio(nn.Module):
    def __init__(self, n_classes, audio, text):
        super().__init__()
        self.audio, self.text = audio, text
        d = AutoConfig.from_pretrained(TEXT_MODEL).hidden_size
        if text:
            self.enc = HFAutoModel.from_pretrained(TEXT_MODEL)
        if audio:
            if audio_all.dim() == 3:
                self.layer_w = nn.Parameter(torch.zeros(audio_all.shape[1]))
            self.a_proj = nn.Sequential(nn.LayerNorm(audio_all.shape[-1]), nn.Dropout(0.2),
                                        nn.Linear(audio_all.shape[-1], d), nn.Tanh())
        if audio and text:
            self.t_norm = nn.LayerNorm(d)
            self.gate = nn.Linear(2 * d, 2)
            self.head_t = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, n_classes))
            self.head_a = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, n_classes))
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, n_classes))

    def forward(self, ids, mask, a=None):
        if self.audio:
            if a.dim() == 3:
                a = (F.softmax(self.layer_w, 0)[None, :, None] * a).sum(1)
            ha = self.a_proj(a)
            if not self.text:
                return self.head(ha), None, ()
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
        if not self.audio:
            return self.head(h), None, ()
        h = self.t_norm(h)
        g = F.softmax(self.gate(torch.cat([h, ha], -1)).float(), -1)
        fused = g[:, :1] * h + g[:, 1:] * ha
        return self.head(fused), g, (self.head_t(h), self.head_a(ha))


def batches(rows, inputs, bs):
    for s in range(0, len(rows), bs):
        b = rows[s:s + bs]
        L = max(len(inputs[r]) for r in b)
        ids = torch.full((len(b), L), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(b), L), dtype=torch.long)
        for i, r in enumerate(b):
            ids[i, :len(inputs[r])] = torch.tensor(inputs[r])
            mask[i, :len(inputs[r])] = 1
        yield b, ids.cuda(), mask.cuda(), audio_all[b].cuda()


@torch.no_grad()
def predict(model, rows, inputs):
    model.eval()
    probs, gates = [], []
    for b, ids, mask, a in batches(rows, inputs, 64):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, g, _ = model(ids, mask, a)
        probs.append(F.softmax(logits.float(), -1).cpu())
        if g is not None:
            gates.append(g.cpu())
    return torch.cat(probs).numpy(), (torch.cat(gates).mean(0).tolist() if gates else None)


def ua_of(rows, prob):
    return ser_metrics([labels[i] for i in y_all[rows]], [labels[i] for i in prob.argmax(1)], labels)["ua"]


def train_one(name, seed, keep_state=False):
    cfg = CONFIGS[name]
    set_seed(seed)
    tr_in, ev_in = get_inputs(cfg["train"], cfg["ctx"]), get_inputs(cfg["eval"], cfg["ctx"])
    model = TextAudio(len(labels), cfg["audio"], cfg["text"]).cuda()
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
        for step, (b, ids, mask, a) in enumerate(batches(perm, tr_in, BATCH)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, _, aux = model(ids, mask, a)
            loss = F.cross_entropy(logits.float(), y[b], weight=w)
            # Without per-branch losses the gate locked onto the fast-learning audio projection
            # and RoBERTa got too little gradient to learn.
            for x in aux:
                loss = loss + F.cross_entropy(x.float(), y[b], weight=w)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 200 == 0:
                print(f"  {name} ep{ep} step {step} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
        dev_p, _ = predict(model, idx["dev"].tolist(), ev_in)
        test_p, gate = predict(model, idx["test"].tolist(), ev_in)
        dua = ua_of(idx["dev"], dev_p)
        hist.append({"epoch": ep, "dev_ua": dua, "test_ua": ua_of(idx["test"], test_p), "sec": time.time() - t0})
        print(f"  {name} ep{ep} dev UA {dua * 100:.2f} | {time.time() - t0:.0f}s", flush=True)
        # Test UA per epoch is only logged; the kept test predictions are those of the epoch chosen on dev.
        if best is None or dua > best["dev_ua"]:
            best = {"dev_ua": dua, "epoch": ep, "dev_prob": dev_p, "test_prob": test_p, "gate": gate}
            if keep_state:
                best["state"] = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
    del model, opt
    torch.cuda.empty_cache()
    return best, hist


OUT = cache / "combined"
OUT.mkdir(parents=True, exist_ok=True)


def tag(name):
    t = name.replace("audio", AUDIO) if CONFIGS[name]["audio"] else name
    # Keeps Whisper-FT results (wasr_*) apart from SenseVoice-FT results (asr_*) of the same config.
    if ASR == "whisper" and t.startswith("asr"):
        t = "w" + t
    return t + FOLD


def save_weights(name, best, hist):
    """Full-system weights in the layout 06_demo.py loads (model.safetensors, tokenizer, config.json)."""
    d = CKPT_DIR / f"ser_{tag(name)}"
    d.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in best.pop("state").items()}, str(d / "model.safetensors"))
    tok.save_pretrained(d)
    cfg = {"class": "TextAudio (04_ser_combined.py)", "config": name, **CONFIGS[name], "labels": labels,
           "text_model": TEXT_MODEL, "max_len": MAX_LEN, "context_turns": CTX, "asr": ASR_NAME,
           # Inference must rebuild the audio features exactly as above: every layer, per-frame layer norm,
           # mean over real frames, first 20 s of audio.
           "audio_encoder": WHISPER if AUDIO == "whisper_turbo" else WAVLM, "audio_feature_shape": list(audio_all.shape[1:]),
           "test_session": TEST_SESSION, "seed": SEED, "best_epoch": best["epoch"], "dev_ua": best["dev_ua"],
           "gate_text_audio": best["gate"], "hist": hist}
    with open(d / "config.json", "w") as fh:
        json.dump(cfg, fh, indent=2)
    print("saved", d)


for name in RUNS:
    f = OUT / f"{tag(name)}_s{SEED}.npz"
    print(f"== {name} | {time.strftime('%H:%M:%S')}", flush=True)
    keep = name == "asr_ctx_audio"
    best, hist = train_one(name, SEED, keep_state=keep)
    if keep:
        save_weights(name, best, hist)
    np.savez(f, dev_prob=best["dev_prob"], test_prob=best["test_prob"],
             meta=json.dumps({"best_epoch": best["epoch"], "dev_ua": best["dev_ua"], "gate": best["gate"], "hist": hist}))
    print(f"== {name} best ep{best['epoch']} dev UA {best['dev_ua'] * 100:.2f} "
          f"test UA {ua_of(idx['test'], best['test_prob']) * 100:.2f} gate(text, audio) {best['gate']}", flush=True)

test = allu.iloc[idx["test"]].reset_index(drop=True)
summary = []
for name in RUNS:
    cfg = CONFIGS[name]
    z = np.load(OUT / f"{tag(name)}_s{SEED}.npz")
    meta = json.loads(str(z["meta"]))
    out = test.copy()
    out["hyp_emotion"] = [labels[i] for i in z["test_prob"].argmax(1)]
    if cfg["eval"] == "gt":
        out = out.drop(columns=["hyp_text"])
    text_desc = f"{TEXT_MODEL} fine-tuned ({EPOCHS} ep, lr {LR}) on {cfg['train']} text" if cfg["text"] else "no text"
    m = evaluate(f"combined_{tag(name)}", DATASET, out,
                 extra={"seed": SEED, "best_epoch": meta["best_epoch"], "dev_ua": meta["dev_ua"],
                        "gate": meta["gate"], "config": cfg},
                 notes=f"{ASR_NAME} ASR; {text_desc}; ctx {cfg['ctx']}; "
                       f"audio {AUDIO if cfg['audio'] else 'none'}; seed {SEED}"
                       + ("; GROUND-TRUTH text (upper bound)" if cfg["eval"] == "gt" else ""))
    if name == "asr_ctx_audio":
        with open(CKPT_DIR / f"ser_{tag(name)}" / "metrics_test.json", "w") as fh:
            json.dump(m, fh, indent=2, ensure_ascii=False)
    summary.append({"system": tag(name), "UA": m["ser"]["ua"] * 100, "WA": m["ser"]["wa"] * 100,
                    "wF1": m["ser"]["weighted_f1"] * 100,
                    "gate audio": meta["gate"][1] if meta["gate"] else None})
print(pd.DataFrame(summary).round(2).to_string())

# Layout read by 06_demo.py. The repo must stay private: the IEMOCAP license forbids redistribution.
if args.push_hub:
    assert get_token() is not None, "log in first: hf auth login (token with write access)"
    api = HfApi()
    api.create_repo(args.push_hub, private=True, exist_ok=True)
    assert api.model_info(args.push_hub).private, f"{args.push_hub} is public, refusing to upload"
    api.upload_folder(folder_path=str(CKPT_DIR / f"ser_{tag('asr_ctx_audio')}"), path_in_repo=f"fold_s{TEST_SESSION}/ser",
                      repo_id=args.push_hub, commit_message=f"SER full system, test session {TEST_SESSION}")
