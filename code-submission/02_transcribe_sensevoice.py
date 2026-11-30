"""Transcribe every IEMOCAP turn of one fold with the fine-tuned SenseVoice-Small from 01_asr_sensevoice.py.

Train and dev transcripts are needed too, so the text branch of 04_ser_combined.py learns under ASR errors.
Unlabeled turns are transcribed as well because they serve as dialogue context.
Output: cache/iemocap/asr_sensevoice_ft<fold>.csv (id, split, hyp_text, sv_emotion), read with --asr sensevoice.

  python 02_transcribe_sensevoice.py --test-session 5
"""
import argparse
import os
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd
from funasr import AutoModel
from huggingface_hub import snapshot_download

from eaasr.common import CACHE_DIR, CKPT_DIR, asr_metrics, canon_emotion, fold_suffix, get_splits, stage_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--test-session", type=int, default=5, choices=[1, 2, 3, 4, 5],
                help="must match the fold of the checkpoint from 01_asr_sensevoice.py")
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--work-root", default=os.environ.get("EAASR_WORK", "/content"))
args = ap.parse_args()

DATASET = "iemocap"
BATCH, TEST_SESSION = args.batch, args.test_session
FOLD = fold_suffix(TEST_SESSION)
WORK_ROOT = Path(args.work_root)

SV_DIR = str(WORK_ROOT / "SenseVoice")
if not os.path.isdir(SV_DIR):
    subprocess.run(["git", "clone", "-q", "https://github.com/FunAudioLLM/SenseVoice", SV_DIR], check=True)

MODEL_DIR = snapshot_download("FunAudioLLM/SenseVoiceSmall", local_dir=str(WORK_ROOT / "sv_model"))
if not os.path.exists(f"{MODEL_DIR}/model.py"):
    shutil.copy(f"{SV_DIR}/model.py", MODEL_DIR)
ckpt = CKPT_DIR / f"sensevoice_{DATASET}{FOLD}" / "model.pt"
print(ckpt, ckpt.exists())
man = stage_dataset(DATASET)
splits = get_splits(man, DATASET, test_session=TEST_SESSION)
model = AutoModel(model=MODEL_DIR, init_param=str(ckpt), trust_remote_code=True,
                  remote_code=f"{SV_DIR}/model.py", device="cuda:0", disable_update=True)

TAG = re.compile(r"<\|([^|]*)\|>")
rows = []
for split, df in splits.items():
    res = model.generate(input=df["path"].tolist(), cache={}, language="en", use_itn=True,
                         batch_size=BATCH, ban_emo_unk=True)
    assert len(res) == len(df)
    for (_, r), out in zip(df.iterrows(), res):
        tags = TAG.findall(out["text"])
        rows.append({"id": r.id, "split": split, "hyp_text": TAG.sub("", out["text"]).strip(),
                     "sv_emotion": next((canon_emotion(t) for t in tags if canon_emotion(t)), None)})
    hyp = pd.DataFrame(rows[-len(df):])
    # Train WER is lower than dev/test: the model was fine-tuned on these utterances.
    print(split, len(df), "WER", round(100 * asr_metrics(df.text.tolist(), hyp.hyp_text.tolist())["wer"], 2))

seen = set(r["id"] for r in rows)
rest = man[~man.id.isin(seen)]
if len(rest):
    res = model.generate(input=rest["path"].tolist(), cache={}, language="en", use_itn=True,
                         batch_size=BATCH, ban_emo_unk=True)
    for (_, r), o in zip(rest.iterrows(), res):
        rows.append({"id": r.id, "split": "unlabeled", "hyp_text": TAG.sub("", o["text"]).strip(), "sv_emotion": None})
    print("unlabeled", len(rest))

out = pd.DataFrame(rows)
dst = CACHE_DIR / DATASET / f"asr_sensevoice_ft{FOLD}.csv"
dst.parent.mkdir(parents=True, exist_ok=True)
out.to_csv(dst, index=False)
print("saved", dst, len(out))
