"""Run the trained full system (fold S5: trained on IEMOCAP sessions 1-4) on clips from outside IEMOCAP.

Pipeline: fine-tuned Whisper turbo ASR -> RoBERTa text branch + frozen Whisper encoder audio branch -> gated fusion.
For each clip it prints the fused prediction, the prediction of each branch alone and the audio gate weight.
Weights come from a private Hugging Face repo (IEMOCAP license forbids redistribution): log in with
`hf auth login` or set HF_TOKEN first. Needs a GPU.

  python 06_demo.py --clips demo/clips
"""
import argparse
import json
from pathlib import Path

import librosa
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import (AutoConfig, AutoFeatureExtractor, AutoModel, AutoTokenizer, WhisperForConditionalGeneration,
                          WhisperModel, WhisperProcessor, pipeline)

ap = argparse.ArgumentParser()
ap.add_argument("--hub-repo", default="master-122025/eaasr-iemocap")
ap.add_argument("--fold-dir", default="fold_s5")
ap.add_argument("--clips", default=str(Path(__file__).resolve().parent / "demo" / "clips"),
                help="folder with clips.csv (file, gold, source) and the wav files")
args = ap.parse_args()

ENCODER = "openai/whisper-large-v3-turbo"
FOLD_DIR = args.fold_dir
local = Path(snapshot_download(args.hub_repo, allow_patterns=[f"{FOLD_DIR}/*"]))
cfg = json.load(open(local / FOLD_DIR / "ser" / "config.json"))
labels = cfg["labels"]
print({k: cfg[k] for k in ["config", "asr", "text_model", "audio_encoder", "context_turns", "best_epoch", "dev_ua"]})
print("test UA of this fold on IEMOCAP:",
      round(json.load(open(local / FOLD_DIR / "ser" / "metrics_test.json"))["ser"]["ua"] * 100, 2))

asr_dir = local / FOLD_DIR / "asr"
proc = WhisperProcessor.from_pretrained(asr_dir)
asr_model = WhisperForConditionalGeneration.from_pretrained(asr_dir, torch_dtype=torch.float16).cuda().eval()
asr = pipeline("automatic-speech-recognition", model=asr_model, tokenizer=proc.tokenizer,
               feature_extractor=proc.feature_extractor, torch_dtype=torch.float16, device="cuda:0")


def load_wav(p):
    return librosa.load(p, sr=16000, mono=True)[0]


def transcribe(wavs):
    out = asr([{"raw": w, "sampling_rate": 16000} for w in wavs], batch_size=8, chunk_length_s=30,
              generate_kwargs={"language": "en", "task": "transcribe"})
    return [o["text"].strip() for o in out]


fe = AutoFeatureExtractor.from_pretrained(ENCODER)
enc = WhisperModel.from_pretrained(ENCODER, torch_dtype=torch.float16).encoder.cuda().eval()


@torch.no_grad()
def audio_features(wavs):
    # Must match training in 04_ser_combined.py: first 20 s, every layer, per-frame layer norm, real frames only.
    wavs = [w[: 16000 * 20] for w in wavs]
    x = fe(wavs, sampling_rate=16000, return_tensors="pt").input_features.cuda().half()
    hs = torch.stack(enc(x, output_hidden_states=True).hidden_states, 1)
    embs = []
    for j, w in enumerate(wavs):
        n = max(1, -(-len(w) // 320))
        embs.append(F.layer_norm(hs[j, :, :n].float(), hs.shape[-1:]).mean(1).half())
    return torch.stack(embs).float()


class TextAudio(nn.Module):
    """Full configuration (text + audio) of TextAudio in 04_ser_combined.py, built without downloading weights."""

    def __init__(self, text_model, n_classes, n_layers, dim):
        super().__init__()
        d = AutoConfig.from_pretrained(text_model).hidden_size
        self.enc = AutoModel.from_config(AutoConfig.from_pretrained(text_model))
        self.layer_w = nn.Parameter(torch.zeros(n_layers))
        self.a_proj = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(0.2), nn.Linear(dim, d), nn.Tanh())
        self.t_norm = nn.LayerNorm(d)
        self.gate = nn.Linear(2 * d, 2)
        self.head_t = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, n_classes))
        self.head_a = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, n_classes))
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, n_classes))

    def forward(self, ids, mask, a):
        a = (F.softmax(self.layer_w, 0)[None, :, None] * a).sum(1)
        ha = self.a_proj(a)
        h = self.t_norm(self.enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0])
        g = F.softmax(self.gate(torch.cat([h, ha], -1)).float(), -1)
        fused = g[:, :1] * h + g[:, 1:] * ha
        return self.head(fused), g, self.head_t(h), self.head_a(ha)


ser_dir = local / FOLD_DIR / "ser"
tok = AutoTokenizer.from_pretrained(ser_dir)
tok.truncation_side = "left"
n_layers, dim = cfg["audio_feature_shape"]
ser = TextAudio(cfg["text_model"], len(labels), n_layers, dim)
ser.load_state_dict(load_file(str(ser_dir / "model.safetensors")), strict=True)
ser = ser.cuda().eval()


def encode(turn, context):
    c = " ".join(context[-cfg["context_turns"]:])
    max_len = cfg["max_len"]
    if c and len(tok(turn, add_special_tokens=False)["input_ids"]) > max_len - 8:
        c = ""
    return (tok(c, turn, truncation="only_first", max_length=max_len) if c else
            tok(turn, truncation=True, max_length=max_len))["input_ids"]


@torch.no_grad()
def predict(turns, contexts, feats):
    ids = [encode(t, c) for t, c in zip(turns, contexts)]
    L = max(map(len, ids))
    x = torch.full((len(ids), L), tok.pad_token_id, dtype=torch.long)
    m = torch.zeros_like(x)
    for i, s in enumerate(ids):
        x[i, :len(s)], m[i, :len(s)] = torch.tensor(s), 1
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits, g, lt, la = ser(x.cuda(), m.cuda(), feats.cuda())
    p = lambda z: F.softmax(z.float(), -1).cpu().numpy()
    return p(logits), g.cpu().numpy(), p(lt), p(la)


clip_dir = Path(args.clips)
CLIPS = pd.read_csv(clip_dir / "clips.csv")
paths = [clip_dir / f for f in CLIPS.file]
wavs = [load_wav(p) for p in paths]
hyps = transcribe(wavs)
# Batches of 16 keep the encoder's 30 s padded input within GPU memory for larger clip sets.
feats = torch.cat([audio_features(wavs[s:s + 16]) for s in range(0, len(wavs), 16)])
# Each clip stands alone, so the dialogue context is empty.
prob, gate, pt, pa = predict(hyps, [[] for _ in hyps], feats)

rows = []
for i, (f, gold) in enumerate(zip(CLIPS.file, CLIPS.gold)):
    rows.append({"clip": f[:-4], "gold": gold, "pred": labels[prob[i].argmax()],
                 **{l: round(float(prob[i, k]), 2) for k, l in enumerate(labels)},
                 "text": labels[pt[i].argmax()], "audio": labels[pa[i].argmax()],
                 "gate audio": round(float(gate[i, 1]), 2), "transcript": hyps[i]})
res = pd.DataFrame(rows)
pd.set_option("display.width", 250, "display.max_rows", 200, "display.max_colwidth", 60)
print(f"correct {(res.gold == res.pred).sum()}/{len(res)}")
print(pd.crosstab(res.gold, res.pred, rownames=["gold"], colnames=["pred"]))
print(res.to_string())

# Clip 06: positive words in a sad voice. Hand-written previous turns show how context shifts the prediction.
if "06_sadvoice_amazing_book.wav" in list(CLIPS.file):
    k = list(CLIPS.file).index("06_sadvoice_amazing_book.wav")
    contexts = {
        "no context": [],
        "sad context": ["I finished it the night before the funeral.", "She gave me that book before she passed away."],
        "happy context": ["I finally finished it this weekend!", "Honestly, it was the best thing I've read all year."],
    }
    p, g, _, _ = predict([hyps[k]] * len(contexts), list(contexts.values()), feats[[k] * len(contexts)])
    print(pd.DataFrame([{"context": n, "pred": labels[p[i].argmax()],
                         **{l: round(float(p[i, j]), 2) for j, l in enumerate(labels)},
                         "gate audio": round(float(g[i, 1]), 2)} for i, n in enumerate(contexts)]).to_string())
