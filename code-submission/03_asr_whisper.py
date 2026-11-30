"""Whisper large-v3-turbo ASR on one IEMOCAP fold, the ASR block of the proposed system.

A. zero-shot decoding of the test session;
B. full fine-tuning on the train split, epoch picked on dev WER, then the same decoding on test;
C. transcripts of every turn (train, dev, test, unlabeled) with the fine-tuned model, for 04_ser_combined.py.

Splits and WER normalization are shared with 01_asr_sensevoice.py, so the two WERs are comparable.
Writes results/iemocap/whisper_turbo_{zeroshot,finetune}<fold>/, checkpoints/whisper_turbo_iemocap<fold>/ and
cache/iemocap/asr_whisper_ft<fold>.csv.

  python 03_asr_whisper.py --test-session 5
"""
import argparse
import shutil
import time

import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfApi, get_token
from transformers import WhisperForConditionalGeneration, WhisperProcessor, get_linear_schedule_with_warmup, pipeline

from eaasr.common import (CACHE_DIR, CKPT_DIR, RESULTS_DIR, asr_metrics, evaluate, fold_suffix, get_splits, gpu_info,
                          load_wav, set_seed, stage_dataset)

ap = argparse.ArgumentParser()
ap.add_argument("--test-session", type=int, default=5, choices=[1, 2, 3, 4, 5])
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--accum", type=int, default=2, help="effective batch 16, same as 04_ser_combined.py")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--push-hub", metavar="REPO_ID",
                help="also upload the fine-tuned checkpoint to <REPO_ID>/fold_s<k>/asr (private repo, needs hf login)")
args = ap.parse_args()

DATASET = "iemocap"
WHISPER = "openai/whisper-large-v3-turbo"
EPOCHS, LR, BATCH, ACCUM, SEED = args.epochs, args.lr, args.batch, args.accum, args.seed
TEST_SESSION = args.test_session
FOLD = fold_suffix(TEST_SESSION)

gpu_info()
set_seed(SEED)
man = stage_dataset(DATASET)
splits = get_splits(man, DATASET, test_session=TEST_SESSION)
print({k: len(v) for k, v in splits.items()})
proc = WhisperProcessor.from_pretrained(WHISPER, language="en", task="transcribe")
GEN = {"language": "en", "task": "transcribe"}


def transcribe(model, df):
    asr = pipeline("automatic-speech-recognition", model=model, tokenizer=proc.tokenizer,
                   feature_extractor=proc.feature_extractor, torch_dtype=torch.float16, device="cuda:0")
    hyps, paths = [], df.path.tolist()
    for s in range(0, len(paths), 256):
        batch = [{"raw": load_wav(p), "sampling_rate": 16000} for p in paths[s:s + 256]]
        hyps += [o["text"].strip() for o in asr(batch, batch_size=32, chunk_length_s=30, generate_kwargs=GEN)]
    return hyps


# A. Zero-shot
model = WhisperForConditionalGeneration.from_pretrained(WHISPER, torch_dtype=torch.float16).cuda().eval()
test = splits["test"].copy()
test["hyp_text"] = transcribe(model, test)
evaluate(f"whisper_turbo_zeroshot{FOLD}", DATASET, test, notes=f"{WHISPER}, no training")
del model
torch.cuda.empty_cache()


# B. Fine-tune
def features(df):
    return [proc.feature_extractor(load_wav(p), sampling_rate=16000, return_tensors="pt").input_features[0].half()
            for p in df.path]


START_ID = proc.tokenizer.convert_tokens_to_ids("<|startoftranscript|>")


def label_ids(texts):
    ids = [proc.tokenizer(t).input_ids for t in texts]
    # The model prepends the start token itself when shifting labels right.
    return [x[1:] if x[0] == START_ID else x for x in ids]


# The encoder sees only 30 s, so the transcript of a longer turn would not match its audio.
train = splits["train"][splits["train"].duration <= 30].reset_index(drop=True)
dev = splits["dev"]
t0 = time.time()
tr_feat, dev_feat = features(train), features(dev)
tr_lab = label_ids(train.text.astype(str).tolist())
print(f"train {len(train)} dev {len(dev)} features {time.time() - t0:.0f}s")

model = WhisperForConditionalGeneration.from_pretrained(WHISPER, torch_dtype=torch.float32).cuda()
model.config.use_cache = False
model.gradient_checkpointing_enable()
model.generation_config.language, model.generation_config.task = "en", "transcribe"
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
steps = EPOCHS * (len(train) // (BATCH * ACCUM))
sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)


@torch.no_grad()
def dev_wer():
    model.eval()
    model.config.use_cache = True
    hyps = []
    for s in range(0, len(dev), 32):
        x = torch.stack(dev_feat[s:s + 32]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(input_features=x, max_new_tokens=128, **GEN)
        hyps += [h.strip() for h in proc.batch_decode(out, skip_special_tokens=True)]
    model.train()
    model.config.use_cache = False
    return asr_metrics(dev.text.tolist(), hyps)["wer"]


best, hist = None, []
model.train()
for ep in range(EPOCHS):
    perm = np.random.permutation(len(train))
    for i, s in enumerate(range(0, len(perm) - BATCH + 1, BATCH)):
        b = perm[s:s + BATCH]
        x = torch.stack([tr_feat[j] for j in b]).cuda().float()
        L = max(len(tr_lab[j]) for j in b)
        y = torch.full((len(b), L), -100, dtype=torch.long)
        for k, j in enumerate(b):
            y[k, :len(tr_lab[j])] = torch.tensor(tr_lab[j])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_features=x, labels=y.cuda()).loss / ACCUM
        loss.backward()
        if (i + 1) % ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        if i % 100 == 0:
            print(f"  ep{ep} step {i} loss {loss.item() * ACCUM:.3f} {time.time() - t0:.0f}s", flush=True)
    w = dev_wer()
    hist.append({"epoch": ep, "dev_wer": w})
    print(f"  ep{ep} dev WER {w * 100:.2f} | {time.time() - t0:.0f}s", flush=True)
    if best is None or w < best["dev_wer"]:
        best = {"epoch": ep, "dev_wer": w, "state": {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}}

# AdamW state for 809M parameters is ~6.5 GB; left on the GPU it runs train-set decoding out of memory.
del opt, sched
model.zero_grad(set_to_none=True)
torch.cuda.empty_cache()
model.load_state_dict(best["state"])
del best["state"]
# Saved in fp16, the dtype used for decoding.
model = model.half().eval()
model.save_pretrained(CKPT_DIR / f"whisper_turbo_{DATASET}{FOLD}")
model.config.use_cache = True
test = splits["test"].copy()
test["hyp_text"] = transcribe(model, test)
evaluate(f"whisper_turbo_finetune{FOLD}", DATASET, test,
         extra={"seed": SEED, "best_epoch": best["epoch"], "hist": hist},
         notes=f"{WHISPER} full fine-tune {EPOCHS} ep, lr {LR}, batch {BATCH * ACCUM}, seed {SEED}, "
               f"epoch picked on dev WER")

# C. Transcripts for every turn
rows = [{"id": i, "split": "test", "hyp_text": h} for i, h in zip(test.id, test.hyp_text)]
for split in ["train", "dev"]:
    df = splits[split]
    hyps = transcribe(model, df)
    rows += [{"id": i, "split": split, "hyp_text": h} for i, h in zip(df.id, hyps)]
    print(split, len(df), "WER", round(100 * asr_metrics(df.text.tolist(), hyps)["wer"], 2), flush=True)
# Unlabeled turns only serve as dialogue context.
seen = set(r["id"] for r in rows)
rest = man[~man.id.isin(seen)]
if len(rest):
    rows += [{"id": i, "split": "unlabeled", "hyp_text": h} for i, h in zip(rest.id, transcribe(model, rest))]
    print("unlabeled", len(rest))
dst = CACHE_DIR / DATASET / f"asr_whisper_ft{FOLD}.csv"
dst.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(dst, index=False)
print("saved", dst, len(rows))

# Layout read by 06_demo.py. The repo must stay private: the IEMOCAP license forbids redistribution.
if args.push_hub:
    assert get_token() is not None, "log in first: hf auth login (token with write access)"
    ckpt = CKPT_DIR / f"whisper_turbo_{DATASET}{FOLD}"
    proc.save_pretrained(ckpt)
    shutil.copy(RESULTS_DIR / DATASET / f"whisper_turbo_finetune{FOLD}" / "metrics_test.json", ckpt / "metrics_test.json")
    api = HfApi()
    api.create_repo(args.push_hub, private=True, exist_ok=True)
    assert api.model_info(args.push_hub).private, f"{args.push_hub} is public, refusing to upload"
    api.upload_folder(folder_path=str(ckpt), path_in_repo=f"fold_s{TEST_SESSION}/asr", repo_id=args.push_hub,
                      commit_message=f"Whisper turbo FT, test session {TEST_SESSION}")
