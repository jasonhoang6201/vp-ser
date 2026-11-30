"""SenseVoice-Small ASR on one IEMOCAP fold: zero-shot, then fine-tune with FunASR, WER on the test session.

Writes results/iemocap/sensevoice_small_{zeroshot,finetune}<fold>/ and the fine-tuned checkpoint to
checkpoints/sensevoice_iemocap<fold>/, which 02_transcribe_sensevoice.py reads.

  python 01_asr_sensevoice.py --test-session 5
"""
import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import funasr
from funasr import AutoModel
from huggingface_hub import snapshot_download

from eaasr.common import CKPT_DIR, canon_emotion, evaluate, fold_suffix, get_splits, gpu_info, stage_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--test-session", type=int, default=5, choices=[1, 2, 3, 4, 5])
ap.add_argument("--max-epoch", type=int, default=10)
ap.add_argument("--lr", type=float, default=2e-4, help="default of the official SenseVoice finetune.sh")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--work-root", default=os.environ.get("EAASR_WORK", "/content"))
args = ap.parse_args()

DATASET = "iemocap"
MAX_EPOCH, LR, SEED, TEST_SESSION = args.max_epoch, args.lr, args.seed, args.test_session
FOLD = fold_suffix(TEST_SESSION)
WORK_ROOT = Path(args.work_root)

# The repo is cloned only for model.py; its requirements.txt pins numpy<=1.26, which breaks pandas/torch on numpy 2.
SV_DIR = str(WORK_ROOT / "SenseVoice")
if not os.path.isdir(SV_DIR):
    subprocess.run(["git", "clone", "-q", "https://github.com/FunAudioLLM/SenseVoice", SV_DIR], check=True)

gpu_info()
MODEL_DIR = snapshot_download("FunAudioLLM/SenseVoiceSmall", local_dir=str(WORK_ROOT / "sv_model"))
if not os.path.exists(f"{MODEL_DIR}/model.py"):
    shutil.copy(f"{SV_DIR}/model.py", MODEL_DIR)
os.chdir(SV_DIR)

man = stage_dataset(DATASET)
splits = get_splits(man, DATASET, test_session=TEST_SESSION)
print({k: len(v) for k, v in splits.items()})

TAG = re.compile(r"<\|([^|]*)\|>")


def parse_sv(raw):
    tags = TAG.findall(raw)
    emo = next((canon_emotion(t) for t in tags if canon_emotion(t)), None)
    return TAG.sub("", raw).strip(), emo


def run_sensevoice(model, df, batch_size=64):
    res = model.generate(input=df["path"].tolist(), cache={}, language="en", use_itn=True,
                         batch_size=batch_size, ban_emo_unk=True)
    assert len(res) == len(df), (len(res), len(df))
    out = df.copy()
    parsed = [parse_sv(r["text"]) for r in res]
    out["raw"] = [r["text"] for r in res]
    out["hyp_text"] = [p[0] for p in parsed]
    out["hyp_emotion"] = [p[1] for p in parsed]
    return out


model = AutoModel(model=MODEL_DIR, trust_remote_code=True, remote_code=f"{SV_DIR}/model.py",
                  device="cuda:0", disable_update=True)
test_zs = run_sensevoice(model, splits["test"])
evaluate(f"sensevoice_small_zeroshot{FOLD}", DATASET, test_zs,
         notes="SenseVoice-Small, no training, ban_emo_unk=True")

# Fine-tuning data in the jsonl format of the SenseVoice README.
TO_TAG = {"neutral": "<|NEUTRAL|>", "joy": "<|HAPPY|>", "anger": "<|ANGRY|>", "sadness": "<|SAD|>"}
WORK = WORK_ROOT / f"sv_ft_{DATASET}{FOLD}"
WORK.mkdir(exist_ok=True)


def write_jsonl(df, path):
    n = 0
    with open(path, "w") as f:
        for _, r in df.iterrows():
            if not r.text.strip():
                continue
            f.write(json.dumps({
                "key": r.id, "source": r.path, "source_len": int(r.duration * 100),
                "target": r.text, "target_len": len(r.text.split()),
                "text_language": "<|en|>", "emo_target": TO_TAG[r.emotion],
                "event_target": "<|Speech|>", "with_or_wo_itn": "<|withitn|>",
            }) + "\n")
            n += 1
    print(path, n)


write_jsonl(splits["train"], WORK / "train.jsonl")
write_jsonl(splits["dev"], WORK / "dev.jsonl")

bin_dir = Path(funasr.__file__).parent / "bin"
train_tool = next(p for p in [bin_dir / "train_ds.py", bin_dir / "train.py"] if p.exists())
OUT = WORK / "out"
print("train tool:", train_tool)

cmd = f"""torchrun --nnodes 1 --nproc_per_node 1 --master_port 29511 {train_tool} \
++model="{MODEL_DIR}" ++trust_remote_code=true ++remote_code="{SV_DIR}/model.py" \
++train_data_set_list="{WORK}/train.jsonl" ++valid_data_set_list="{WORK}/dev.jsonl" \
++dataset_conf.data_split_num=1 ++dataset_conf.batch_sampler="BatchSampler" \
++dataset_conf.batch_size=6000 ++dataset_conf.sort_size=1024 ++dataset_conf.batch_type="token" \
++dataset_conf.num_workers=4 \
++train_conf.max_epoch={MAX_EPOCH} ++train_conf.log_interval=50 ++train_conf.resume=false \
++train_conf.validate_interval=500 ++train_conf.save_checkpoint_interval=500 \
++train_conf.keep_nbest_models=5 ++train_conf.avg_nbest_model=3 ++train_conf.use_deepspeed=false \
++optim_conf.lr={LR} ++seed={SEED} ++output_dir="{OUT}" """
subprocess.run(f'{cmd} 2>&1 | tee {WORK}/train.log | grep -E "loss|acc|Validate|Error|error" | tail -n 400',
               shell=True)

cks = sorted(OUT.glob("model.pt*"), key=os.path.getmtime)
pick = next((c for key in ["avg", "best"] for c in cks if key in c.name), cks[-1] if cks else None)
print("picked checkpoint:", pick)

ft = AutoModel(model=MODEL_DIR, init_param=str(pick), trust_remote_code=True,
               remote_code=f"{SV_DIR}/model.py", device="cuda:0", disable_update=True)
test_ft = run_sensevoice(ft, splits["test"])
evaluate(f"sensevoice_small_finetune{FOLD}", DATASET, test_ft,
         notes=f"SenseVoice-Small fine-tuned {MAX_EPOCH} ep, lr {LR}, seed {SEED}, ckpt {pick.name}")

dst = CKPT_DIR / f"sensevoice_{DATASET}{FOLD}"
dst.mkdir(parents=True, exist_ok=True)
shutil.copy(pick, dst / pick.name)
shutil.copy(WORK / "train.log", dst / "train.log")
print("saved to", dst)
# FunASR logs no dev acc for SenseVoice, so keep_nbest never prunes and the 2.7 GB checkpoints fill the disk.
for c in OUT.glob("model.pt*"):
    c.unlink()
