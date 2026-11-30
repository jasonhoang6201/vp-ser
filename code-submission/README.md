# Emotion-aware speech recognition on IEMOCAP: code

Code for the final project of the Voice Processing course: ASR (SenseVoice-Small, Whisper large-v3-turbo) and
speech emotion recognition (SER) on IEMOCAP, 4 classes, leave-one-session-out over 5 folds. The experiments ran on
Google Colab with an L4 GPU.

## Files

| File | Purpose |
|---|---|
| `00_prep_iemocap.py` | Converts the official IEMOCAP release into the manifest and wav tar used by every other script. |
| `01_asr_sensevoice.py` | SenseVoice-Small: scores the original model, fine-tunes it on IEMOCAP, scores it again (WER). |
| `02_transcribe_sensevoice.py` | Transcribes every IEMOCAP turn with the fine-tuned SenseVoice from `01`. |
| `03_asr_whisper.py` | Whisper large-v3-turbo: scores the original model, fine-tunes it, scores it again, then transcribes every turn. |
| `04_ser_combined.py` | SER system (RoBERTa on the transcript + previous dialogue turns, frozen audio encoder, gated fusion) and its ablations. |
| `05_compare_results.py` | Averages the 5 folds and writes the result tables of the report. |
| `06_demo.py` | Runs the trained system on the clips in `demo/clips/`, which are not from IEMOCAP. |
| `eaasr/common.py` | Shared code: paths, loading data, train/dev/test split, WER, UA/WA/F1, writing results. |
| `run_colab.ipynb` | Runs `01` to `06` for one fold on Colab. |
| `requirements.txt` | Python packages. |
| `results/` | The `metrics_test.json` of each run used in the report, and `summary.md` from `05`. |
| `demo/clips/` | 6 wav clips and `clips.csv` (file, label, source corpus). |

## Preparation

1. **IEMOCAP.** Get `IEMOCAP_full_release` from USC (license required). The data cannot be redistributed, so this
   folder contains no audio, transcripts or weights.
2. **Packages.** `pip install -r requirements.txt`. The GPU scripts need a CUDA GPU; an L4 (24 GB) was used.
3. **Data files.** Run `00` once (CPU, Python standard library only):

   ```bash
   python 00_prep_iemocap.py /path/to/IEMOCAP_full_release /path/to/out
   ```

   Then copy `iemocap_manifest.csv` and `iemocap_16k.tar` from `/path/to/out` into `$EAASR_DRIVE/data/`.
4. **Paths.** The scripts read three environment variables. The defaults are for Colab with Google Drive mounted:

   | Variable | Default | Used for |
   |---|---|---|
   | `EAASR_DRIVE` | `/content/drive/MyDrive/vp-ck` | input `data/`; outputs `results/`, `checkpoints/`, `cache/` |
   | `EAASR_LOCAL` | `/content/eaasr_data` | local disk where the wav tar is extracted on first use |
   | `EAASR_WORK` | `/content` | SenseVoice repo clone and temporary fine-tuning files (`01`, `02`) |

5. **Hugging Face login** (`hf auth login`), only for `06` (read access to the private weight repo) and for
   `--push-hub` (write access).

## How to run

On Colab: put this folder on Drive, open `run_colab.ipynb`, set `TEST_SESSION` and `CODE_DIR`, and run all cells.

From a shell, one fold at a time (`--test-session` 1 to 5 picks the test session):

```bash
python 01_asr_sensevoice.py --test-session 5
python 02_transcribe_sensevoice.py --test-session 5
python 03_asr_whisper.py --test-session 5
python 04_ser_combined.py --test-session 5
python 04_ser_combined.py --test-session 5 --audio wavlm --runs asr_ctx_audio
python 04_ser_combined.py --test-session 5 --asr sensevoice --runs asr_ctx_audio
```

Repeat for sessions 1 to 4, then copy `$EAASR_DRIVE/results/iemocap/` into `results/iemocap/` and run:

```bash
python 05_compare_results.py
python 06_demo.py
```

Default arguments are the settings used in the report. Run `python <script> -h` for the full list.

## Inputs and outputs of each script

Paths in this table are under `$EAASR_DRIVE`. `<fold>` is empty for test session 5 and `_f1` to `_f4` for
sessions 1 to 4.

| Script | Needs | Writes |
|---|---|---|
| `00` | `IEMOCAP_full_release/` | `iemocap_manifest.csv` (one row per turn: id, session, speaker, text, emotion, duration, dialogue, start/end time), `iemocap_16k.tar` |
| `01` | `data/` | `results/iemocap/sensevoice_small_zeroshot<fold>/`, `sensevoice_small_finetune<fold>/`; `checkpoints/sensevoice_iemocap<fold>/model.pt` |
| `02` | `data/`, checkpoint from `01` | `cache/iemocap/asr_sensevoice_ft<fold>.csv` (id, split, transcript) |
| `03` | `data/` | `results/iemocap/whisper_turbo_zeroshot<fold>/`, `whisper_turbo_finetune<fold>/`; `checkpoints/whisper_turbo_iemocap<fold>/`; `cache/iemocap/asr_whisper_ft<fold>.csv` |
| `04` | `data/`, transcripts from `03` (or `02` with `--asr sensevoice`) | `results/iemocap/combined_<config><fold>/`; `checkpoints/ser_<config><fold>/` (full system only); `cache/iemocap/combined/` (dev/test probabilities); audio encoder features in `cache/iemocap/*_layers.npz`, computed on the first run and reused |
| `05` | `results/iemocap/` in this folder | `results/summary.md` |
| `06` | Hugging Face repo `master-122025/eaasr-iemocap` (fold 5 weights), `demo/clips/` | printed tables only |

Each result folder holds `metrics_test.json` (WER and/or UA, WA, F1, recall per class, confusion matrix) and
`predictions_test.csv` (per-utterance output; not included here because of the IEMOCAP license).

Result folder names of `04` and what they are:

| `<config>` | Text | Context | Audio |
|---|---|---|---|
| `wasr_ctx_whisper_turbo` | Whisper-FT transcript | 3 previous turns | Whisper encoder |
| `wasr_ctx` | Whisper-FT transcript | 3 previous turns | none |
| `wasr_whisper_turbo` | Whisper-FT transcript | none | Whisper encoder |
| `whisper_turbo_only` | none | none | Whisper encoder |
| `gt_ctx_whisper_turbo` | human transcript | 3 previous turns | Whisper encoder |
| `gt_ctx` | human transcript | 3 previous turns | none |
| `wasr_ctx_wavlm` | Whisper-FT transcript | 3 previous turns | WavLM-large (`--audio wavlm`) |
| `asr_ctx_whisper_turbo` | SenseVoice-FT transcript (`--asr sensevoice`) | 3 previous turns | Whisper encoder |

## Uploading weights

`06` loads the weights from Hugging Face. To upload them after training, add `--push-hub <REPO_ID>` to `03` and to
the default `04` command. They go to `<REPO_ID>/fold_s<k>/asr` and `fold_s<k>/ser`. The repo is created as private,
and the scripts refuse to upload to a public one.

## Demo clips

`demo/clips/clips.csv` lists the source of each clip: Expresso `ex01_happy_00049` and `ex01_sad_00049` (the same
sentence read happy and sad, resampled to 16 kHz), and CREMA-D `1041_IWW_ANG_XX`, `1066_TSI_NEU_XX`,
`1089_MTI_SAD_XX`, `1074_TAI_HAP_XX`.
