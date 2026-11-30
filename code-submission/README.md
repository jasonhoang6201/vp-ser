# Emotion-Aware Speech Recognition on IEMOCAP: code

Code behind every number in the report: IEMOCAP, 4 classes, leave-one-session-out over 5 folds, seed 42.

## Files

| Path | Role |
|---|---|
| `eaasr/common.py` | splits, WER (Whisper English normalizer), UA/WA/F1, result storage |
| `00_prep_iemocap.py` | builds the manifest and the 16 kHz wav tar from the official IEMOCAP release (CPU, stdlib only) |
| `01_asr_sensevoice.py` | SenseVoice-Small zero-shot and fine-tune, WER |
| `02_transcribe_sensevoice.py` | SenseVoice-FT transcripts for every turn (reads the checkpoint of `01`) |
| `03_asr_whisper.py` | Whisper large-v3-turbo zero-shot and fine-tune, WER; Whisper-FT transcripts for every turn |
| `04_ser_combined.py` | proposed system (RoBERTa + dialogue context + audio encoder, gated fusion) and ablation |
| `05_compare_results.py` | rebuilds every result table of the report from `results/` |
| `06_demo.py`, `demo/clips/` | trained system (fold S5) on 6 clips from outside IEMOCAP |
| `results/iemocap/<system>[_f<k>]/metrics_test.json` | per-fold test metrics; no suffix is test session 5, `_f1`..`_f4` are sessions 1..4 |
| `results/summary.md` | the report tables, output of `05_compare_results.py` |

IEMOCAP may not be redistributed, so the data, transcripts and per-utterance predictions are not included.

## Setup

GPU scripts ran on Google Colab with an L4 GPU. Paths come from two environment variables:

- `EAASR_DRIVE` (default `/content/drive/MyDrive/vp-ck`): holds `data/`, and receives `results/`, `checkpoints/`, `cache/`
- `EAASR_LOCAL` (default `/content/eaasr_data`): local disk where the wav tar is extracted

```bash
pip install -r requirements.txt
python 00_prep_iemocap.py /path/to/IEMOCAP_full_release /path/to/out
```

Copy `iemocap_manifest.csv` and `iemocap_16k.tar` from `/path/to/out` to `$EAASR_DRIVE/data/`.

## Running one fold

Each GPU script runs one fold, chosen by `--test-session` (5, 1, 2, 3, 4). Hyperparameters default to the values
used in the report. Order for each fold:

| Command | Results | Report |
|---|---|---|
| `python 01_asr_sensevoice.py --test-session K` | `sensevoice_small_zeroshot`, `sensevoice_small_finetune` | ASR WER table |
| `python 02_transcribe_sensevoice.py --test-session K` | `cache/iemocap/asr_sensevoice_ft.csv` | |
| `python 03_asr_whisper.py --test-session K` | `whisper_turbo_zeroshot`, `whisper_turbo_finetune` | ASR WER table |
| `python 04_ser_combined.py --test-session K` | `combined_wasr_ctx_whisper_turbo` | proposed system |
| | `combined_wasr_ctx` | without audio |
| | `combined_wasr_whisper_turbo` | without context |
| | `combined_whisper_turbo_only` | without text |
| | `combined_gt_ctx_whisper_turbo` | ground-truth text, full system |
| | `combined_gt_ctx` | ground-truth text, no audio |
| `python 04_ser_combined.py --test-session K --audio wavlm --runs asr_ctx_audio` | `combined_wasr_ctx_wavlm` | audio encoder table |
| `python 04_ser_combined.py --test-session K --asr sensevoice --runs asr_ctx_audio` | `combined_asr_ctx_whisper_turbo` | transcript source table |

Approximate time per fold on an L4: `01` 40 min, `02` 12 min, `03` 80 min, `04` 10-15 min per configuration.

To publish the trained weights used by `06_demo.py`, add `--push-hub <REPO_ID>` to steps `03` and `04` (default
command of `04` only). After `hf auth login` with a write token, they upload to a private repo under
`fold_s<k>/asr` and `fold_s<k>/ser`. Leave the flag out when re-running the experiments.

After all 5 folds, copy `$EAASR_DRIVE/results/iemocap/` into `results/iemocap/` and run
`python3 05_compare_results.py`: `results/summary.md` holds the report numbers (mean over 5 folds).

## Evaluation protocol (`eaasr/common.py`)

- 4 classes: neutral, happy (merged with excited), angry, sad; 5531 labeled utterances out of 10039 turns.
- Test is one session; dev is a random 10% (seed 42) of the other four. Each ASR model is fine-tuned again for
  every fold, so test transcripts never come from a model that heard that session.
- Epochs are picked on dev (dev WER for ASR, dev UA for SER), never on test.
- WER: reference and hypothesis both go through the Whisper English normalizer. SER: UA (main), WA, macro-F1,
  weighted-F1.
- Dialogue context uses every turn of the dialogue in time order, labeled or not.

## Demo

`06_demo.py` loads the fold-S5 weights (Whisper-FT ASR and the full SER system) from the private Hugging Face repo
filled by `--push-hub`, and needs read access to it (`hf auth login`). Clips in `demo/clips/` come from Expresso (`ex01_happy_00049`,
`ex01_sad_00049`, resampled to 16 kHz) and CREMA-D (`1041_IWW_ANG_XX`, `1066_TSI_NEU_XX`, `1089_MTI_SAD_XX`,
`1074_TAI_HAP_XX`); `clips.csv` lists file, gold label and source.
