"""Background-paper figures, redrawn for the report and slides, as .drawio files with PNG exports next to them.

  python3 paper-review/figures/make_paper_figures.py [out_dir]

fig_cai2021_mtl: Cai et al. (Interspeech 2021), Figure 1 and Section 3.
fig_mf_aed_aec: He et al. (ICASSP 2024), Section 2 and Eqs. 1-17.
fig_mf_aed_aec_mir: the MIR block of He et al., Eqs. 8-11.
fig_li2023_pipeline: Li et al. (Interspeech 2023), the analysis pipeline of Sections 3 and 4.
Faded parts exist only during training. Style helpers live in the research-paper skill (scripts/drawio_system.py).
"""
import os
import sys

sys.path.insert(0, os.path.expanduser("~/.claude/skills/research-paper/scripts"))
from drawio_lib import Fig  # noqa: E402
import drawio_system as ds  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))


def cai2021():
    g = Fig("fig_cai2021_mtl")
    src = ds.io_input(g, 530, 20, "Audio", w=180, h=50)
    w2v = ds.box(g, 510, 120, 220, 56, "wav2vec 2.0 base", "pre", "flame")
    ds.tensor(g, 760, 120, 6, 4, "T frames", "768 dims")
    j = ds.dot(g, 620, 230)

    def train_branch():
        asr = ds.box(g, 310, 290, 220, 50, "ASR head (FC)", "new", "flame")
        ds.tensor(g, 196, 287, 6, 4, "T frames", "32 characters", row_side="left", kind="pred")
        ctc = ds.box(g, 310, 500, 220, 50, "CTC loss", "warn")
        gold_t = ds.box(g, 20, 500, 180, 50, "Gold transcript", "io")
        ce = ds.box(g, 710, 500, 220, 50, "Cross-entropy loss", "warn")
        gold_e = ds.box(g, 1040, 500, 180, 50, "Emotion label", "io")
        total = ds.box(g, 510, 640, 220, 56, "Total loss", "core", size=16)
        # Both loss arrows enter from the sides, so the formula goes below the block.
        ds.note(g, 545, 710, "L = L<sub>CE</sub> + α · L<sub>CTC</sub>")
        return asr, ctc, gold_t, ce, gold_e, total

    asr, ctc, gold_t, ce, gold_e, total = ds.faded(g, train_branch)

    # Pooling has no parameters, so it is written beside the arrow, not drawn as a block.
    ds.op_label(g, 810, 300, "sum over frames", align="right")
    ds.tensor(g, 836, 280, 1, 4, "", "768 dims", kind="pooled")
    ser = ds.box(g, 710, 390, 220, 50, "SER head (FC)", "new", "flame")
    ds.tensor(g, 666, 387, 1, 4, "", "4 emotions", row_side="left", kind="pred")
    out = ds.box(g, 1060, 390, 160, 50, "Emotion", "io")

    ds.arrow(g, src, w2v, exit=(0.5, 1), entry=(0.5, 0))
    ds.arrow(g, w2v, j, head=False, exit=(0.5, 1))
    ds.arrow(g, j, ser, entry=(0.5, 0), points=[(820, 230)])
    ds.arrow(g, ser, out, exit=(1, 0.5), entry=(0, 0.5))

    def train_arrows():
        ds.arrow(g, j, asr, entry=(0.5, 0), points=[(420, 230)])
        ds.arrow(g, asr, ctc, "per-frame probs", exit=(0.5, 1), entry=(0.5, 0))
        ds.arrow(g, gold_t, ctc, exit=(1, 0.5), entry=(0, 0.5))
        ds.arrow(g, ser, ce, exit=(0.5, 1), entry=(0.5, 0))
        ds.arrow(g, gold_e, ce, exit=(0, 0.5), entry=(1, 0.5))
        ds.arrow(g, ctc, total, exit=(0.5, 1), entry=(0, 0.5), points=[(420, 668)])
        ds.arrow(g, ce, total, exit=(0.5, 1), entry=(1, 0.5), points=[(820, 668)])

    ds.faded(g, train_arrows)
    ds.legend(g, 20, 760, train_only=True)
    g.save(OUT)
    g.export(OUT)


def mf_aed_aec():
    g = Fig("fig_mf_aed_aec")
    src = ds.io_input(g, 440, 20, "Audio", w=180, h=50)
    j = ds.dot(g, 530, 110)
    hub = ds.box(g, 0, 150, 220, 56, "HuBERT base", "pre", "flame")
    ds.tensor(g, 250, 150, 6, 4, "m frames", "768 dims")
    ds.op_label(g, 250, 124, "H<sub>S</sub>")
    wsp = ds.box(g, 690, 150, 220, 56, "Whisper medium.en", "pre", "lock")
    bert = ds.box(g, 690, 340, 220, 56, "BERT base", "pre", "flame")
    ds.tensor(g, 576, 340, 6, 4, "n tokens", "768 dims", row_side="left")
    ds.op_label(g, 576, 314, "H<sub>T</sub>")

    cme = ds.box(g, 400, 480, 260, 56, "Cross-modal attention (×2)", "new", "flame")
    ds.side_notes(g, 400, 480, 260, 56, ["Q = H<sub>S</sub>, K = V = H<sub>T</sub>",
                                         "Q = H<sub>T</sub>, K = V = H<sub>S</sub>"], side="left")
    mir = ds.box(g, 400, 600, 260, 56, "MIR: shared speech-text part", "new", "flame")
    # Concat and pooling have no parameters: a merge point plus a written operation, not a block.
    cat = ds.dot(g, 530, 740)
    ds.op_label(g, 520, 790, "concat + average over time", align="right")
    ds.tensor(g, 548, 776, 1, 4, "", "fused vector", kind="pooled")
    cls = ds.box(g, 400, 880, 260, 56, "Emotion classifier (FC)", "new", "flame")
    ds.tensor(g, 356, 880, 1, 4, "", "4 emotions", row_side="left", kind="pred")
    out = ds.box(g, 430, 1000, 200, 50, "Emotion", "io")

    ds.arrow(g, src, j, head=False, exit=(0.5, 1))
    ds.arrow(g, j, hub, entry=(0.5, 0), points=[(110, 110)])
    ds.arrow(g, j, wsp, entry=(0.5, 0), points=[(800, 110)])
    ds.arrow(g, wsp, bert, "ASR transcript", exit=(0.5, 1), entry=(0.5, 0))
    # Enter from the top so the line does not run between the two Q/K/V notes on the left.
    ds.arrow(g, hub, cme, exit=(0.5, 1), entry=(0.15, 0), points=[(110, 440), (439, 440)])
    ds.arrow(g, bert, cme, exit=(0.5, 1), entry=(0.75, 0), points=[(800, 440), (595, 440)])
    ds.arrow(g, cme, mir, exit=(0.5, 1), entry=(0.5, 0))
    ds.arrow(g, cme, cat, head=False, exit=(1, 0.5), points=[(720, 508), (720, 740)])
    ds.arrow(g, mir, cat, head=False, exit=(0.5, 1))
    ds.arrow(g, cat, cls, entry=(0.5, 0))
    ds.arrow(g, cls, out, exit=(0.5, 1), entry=(0.5, 0))

    def train_part():
        k = ds.dot(g, 960, 368)
        aed = ds.box(g, 1010, 480, 230, 56, "AED head (FC)", "new", "flame")
        ds.note(g, 1010, 537, "KEEP / DELETE / CHANGE per token")
        aec = ds.box(g, 1010, 600, 230, 56, "AEC decoder", "new", "flame")
        ds.side_notes(g, 1010, 600, 230, 56, ["correct word for CHANGE tokens"], gap=10)
        # Straight above the AED head: a short vertical arrow, its label written beside the line, not on it.
        gold = ds.box(g, 1025, 370, 200, 50, "Gold transcript", "io")
        ds.op_label(g, 1135, 437, "labels")
        total = ds.box(g, 1010, 880, 230, 56, "Total loss", "core", size=16)
        ds.note(g, 960, 950, "L = L<sub>emo</sub> + 0.1 · (3 · L<sub>AED</sub> + L<sub>AEC</sub>)")
        ds.arrow(g, bert, k, head=False, exit=(1, 0.5))
        ds.arrow(g, k, aed, entry=(0, 0.5), points=[(960, 508)])
        ds.arrow(g, k, aec, entry=(0, 0.5), points=[(960, 628)])
        ds.arrow(g, gold, aed, exit=(0.5, 1), entry=(0.5, 0))
        # Route right of the AEC note so the line never crosses its text.
        ds.arrow(g, aed, total, "L<sub>AED</sub>", exit=(1, 0.5), entry=(1, 0.5),
                 points=[(1442, 508), (1442, 908)], label_pos=0.3)
        ds.arrow(g, aec, total, "L<sub>AEC</sub>", exit=(0.5, 1), entry=(0.5, 0))
        ds.arrow(g, cls, total, "L<sub>emo</sub>", exit=(1, 0.5), entry=(0, 0.5))

    ds.faded(g, train_part)
    ds.legend(g, 20, 1090, train_only=True)
    g.save(OUT)
    g.export(OUT)


def mir():
    """MIR block of MF-AED-AEC (Sec 2.5, Eqs. 8-11): the concatenated sequence is the query, each modality the key/value."""
    g = Fig("fig_mf_aed_aec_mir")

    def anchor(x, y):
        return g.raw(x, y, 1, 1, "", "html=1;fillColor=none;strokeColor=none;")

    # Audio columns take palette 0-2 and text columns 3-5, so the concatenated grid shows which vector came from where.
    ds.op_label(g, 350, 14, "H<sub>S</sub>: audio")
    ds.tensor(g, 350, 40, 3, 4, "m frames")
    ds.op_label(g, 570, 14, "H<sub>T</sub>: text")
    ds.tensor(g, 570, 40, 3, 4, "n tokens", first=3)
    g.line(371, 128, 371, 160, "#555555", 1.5)
    g.line(591, 128, 591, 160, "#555555", 1.5)
    g.line(371, 160, 591, 160, "#555555", 1.5)
    g.line(481, 160, 481, 180, "#555555", 1.5)
    ds.op_label(g, 600, 149, "concat: stack the vectors")
    ds.op_label(g, 432, 197, "H<sub>ST</sub>", align="right")
    ds.tensor(g, 439, 182, 6, 4, "m + n vectors", "768 dims")
    g.line(481, 266, 481, 290, "#555555", 1.5)
    j = ds.dot(g, 481, 290)

    a1 = ds.box(g, 250, 340, 240, 64, "Cross-attention 1<br>Q = H<sub>ST</sub>, K = V = audio", "new", "flame")
    a2 = ds.box(g, 590, 340, 240, 64, "Cross-attention 2<br>Q = H<sub>ST</sub>, K = V = text", "new", "flame")
    ds.arrow(g, j, a1, "query", entry=(0.5, 0), points=[(370, 290)], label_pos=-0.3)
    ds.arrow(g, j, a2, "query", entry=(0.5, 0), points=[(710, 290)], label_pos=-0.3)

    ds.op_label(g, 60, 340, "H<sub>S</sub><sup>spe</sup>: audio after CME")
    ds.tensor(g, 100, 366, 3, 4)
    ds.arrow(g, anchor(148, 372), a1, "key, value", entry=(0, 0.5))
    ds.op_label(g, 890, 340, "H<sub>T</sub><sup>spe</sup>: text after CME")
    ds.tensor(g, 935, 366, 3, 4, first=3)
    ds.arrow(g, anchor(930, 372), a2, "key, value", entry=(1, 0.5))

    # One output per query vector, so both outputs have m + n columns whatever the key length.
    o1, o2 = anchor(370, 468), anchor(710, 468)
    ds.arrow(g, a1, o1, exit=(0.5, 1))
    ds.arrow(g, a2, o2, exit=(0.5, 1))
    ds.tensor(g, 328, 470, 6, 4)
    ds.op_label(g, 318, 476, "m + n vectors,", align="right")
    ds.op_label(g, 318, 498, "values from audio only", align="right")
    ds.tensor(g, 668, 470, 6, 4)
    ds.op_label(g, 762, 476, "m + n vectors,")
    ds.op_label(g, 762, 498, "values from text only")

    k = ds.dot(g, 540, 620)
    ds.arrow(g, anchor(370, 527), k, head=False, points=[(370, 620)])
    ds.arrow(g, anchor(710, 527), k, head=False, points=[(710, 620)])
    ds.op_label(g, 362, 560, "× mask (0 to 1)", align="right")
    ds.op_label(g, 718, 560, "× mask (0 to 1)")
    ds.arrow(g, k, anchor(540, 678))
    ds.op_label(g, 550, 636, "sum, + H<sub>ST</sub>, LayerNorm")
    ds.op_label(g, 488, 695, "H<sub>ST</sub><sup>inv</sup>", align="right")
    ds.tensor(g, 498, 680, 6, 4, "m + n vectors", "768 dims")

    ds.note(g, 250, 790, "Cross-attention 1: every value comes from audio, whatever the query is.")
    ds.note(g, 250, 815, "Cross-attention 2: a text query may match only text keys; nothing forces it to look at audio.")
    ds.note(g, 250, 840, "Mask: learned from the emotion loss only; no loss checks that the kept part is really shared.")
    g.save(OUT)
    g.export(OUT)


def li_bell_lai2022():
    """Li, Bell, Lai (ICASSP 2022), Section 4. Fusion order follows the text ("low to high level");
    the query/key roles inside each co-attention are not stated, so they are not drawn."""
    g = Fig("fig_li_bell_lai2022")
    src = ds.io_input(g, 400, 20, "Audio", w=220, h=50)
    j = ds.dot(g, 510, 105)

    # One pretrained ASR model reused for two outputs, so its encoder and CTC decoding share one frame.
    # Title on the right: the audio arrow enters the frame on the left half.
    g.raw(380, 115, 700, 205, "wav2vec2-base-960h",
          f"rounded=1;dashed=1;fillColor=none;strokeColor=#666666;verticalAlign=top;align=right;spacingRight=10;"
          f"spacingTop=4;html=1;{ds.FONT}fontSize=13;fontStyle=1;arcSize=4;")
    w2v = ds.box(g, 400, 250, 220, 56, "Encoder", "pre")
    ctc = ds.box(g, 840, 250, 220, 56, "CTC decoder", "pre")
    # One stack of per-layer hidden states beside each output of the encoder, two colours only: the yellow
    # grid is the layer that output takes (the middle one going down, the last one going to CTC).
    # Both stacks carry the same braces and labels.
    stack = dict(cols=5, rows=4, layers=4, off=7, col_label="T frames", row_label="768 dims",
                 depth_label="12 layers")
    ds.layer_stack(g, 650, 180, highlight=3, **stack)
    g.text(670, 284, 120, 18, "final layer", 12, ds.TENSOR_INK)
    # Equal gaps on both sides of the downward arrow at x = 510: label ends at 494, stack starts at 526.
    ds.layer_stack(g, 526, 390, highlight=1, **stack)
    ds.op_label(g, 494, 396, "middle layer", align="right")
    ds.heatmap(g, 182, 230, 8, 4, "MFCC", cell=12)
    ds.op_label(g, 162, 249, "max pool", align="right")
    # The text branch has the longest path down to Co-attention 2, so its blocks spread over that height.
    bert = ds.box(g, 840, 416, 220, 56, "BERT", "pre")

    enc_m = ds.box(g, 60, 490, 220, 56, "2 BiLSTM + self-attention", "new", "flame")
    enc_h = ds.box(g, 400, 490, 220, 56, "2 BiLSTM + self-attention", "new", "flame")
    enc_t = ds.box(g, 840, 582, 220, 56, "2 BiLSTM + self-attention", "new", "flame")

    co1 = ds.box(g, 230, 620, 220, 56, "Co-attention 1", "core", "flame")
    co2 = ds.box(g, 400, 740, 220, 56, "Co-attention 2", "core", "flame")
    cls = ds.box(g, 400, 860, 220, 50, "FC + softmax", "new", "flame")
    ds.tensor(g, 356, 857, 1, 4, "", "4 emotions", row_side="left", kind="pred")
    out = ds.box(g, 420, 970, 180, 50, "Emotion", "io")

    ds.arrow(g, src, j, head=False, exit=(0.5, 1))
    ds.arrow(g, j, enc_m, entry=(0.5, 0), points=[(170, 105)])
    ds.arrow(g, j, w2v, entry=(0.5, 0))
    ds.arrow(g, w2v, enc_h, exit=(0.5, 1), entry=(0.5, 0))
    ds.arrow(g, w2v, ctc, exit=(1, 0.5), entry=(0, 0.5))
    ds.arrow(g, ctc, bert, exit=(0.5, 1), entry=(0.5, 0))
    ds.op_label(g, 958, 350, "ASR text")
    ds.arrow(g, bert, enc_t, exit=(0.5, 1), entry=(0.5, 0))
    ds.arrow(g, enc_m, co1, exit=(0.5, 1), entry=(0, 0.5), points=[(170, 648)])
    ds.arrow(g, enc_h, co1, exit=(0.5, 1), entry=(1, 0.5), points=[(510, 648)])
    ds.arrow(g, co1, co2, exit=(0.5, 1), entry=(0, 0.5), points=[(340, 768)])
    ds.arrow(g, enc_t, co2, exit=(0.5, 1), entry=(1, 0.5), points=[(950, 768)])
    # Written beside the parallel lines at one height, so the level names read as a row.
    for x, text in ((178, "frame level"), (518, "utterance level")):
        ds.op_label(g, x, 575, text)
    ds.op_label(g, 958, 692, "dialog level")
    # Each encoder ends in self-attention that pools the sequence into one vector (64 nodes, Section 4.1):
    # a striped single column on the other side of the line from the level name, same 8 px gap.
    for x, y in ((148, 558), (488, 558), (928, 675)):
        ds.tensor(g, x, y, 1, 4, "", "64 dims", row_side="left", kind="pooled")
    # Co-attention concatenates its two directions (Eqs. 1-4), so its output is twice the input width.
    ds.tensor(g, 318, 690, 1, 4, "", "128 dims", row_side="left", kind="pooled")
    ds.arrow(g, co2, cls, exit=(0.5, 1), entry=(0.5, 0))
    ds.arrow(g, cls, out, exit=(0.5, 1), entry=(0.5, 0))

    def train_part():
        gold = ds.box(g, 1140, 30, 200, 50, "Gold transcript", "io")
        lasr = ds.box(g, 1140, 250, 200, 56, "ASR loss", "warn")
        total = ds.box(g, 840, 857, 220, 56, "Total loss", "core", size=16)
        ds.note(g, 840, 923, "L = 0.2 · L<sub>ASR</sub> + 0.8 · L<sub>SER</sub>")
        ds.arrow(g, gold, lasr, exit=(0.5, 1), entry=(0.5, 0))
        ds.arrow(g, ctc, lasr, exit=(1, 0.5), entry=(0, 0.5))
        ds.arrow(g, lasr, total, "L<sub>ASR</sub>", exit=(0.5, 1), entry=(1, 0.5), points=[(1240, 885)])
        ds.arrow(g, cls, total, "L<sub>SER</sub>", exit=(1, 0.5), entry=(0, 0.5))

    ds.faded(g, train_part)
    # No lock badge: the paper does not say whether wav2vec2 and BERT are frozen.
    ds.legend(g, 60, 1050, icons=("flame",), train_only=True)
    g.save(OUT)
    g.export(OUT)


def li2023():
    """Li et al. (Interspeech 2023), Sections 3 and 4: an analysis pipeline, no new model."""
    g = Fig("fig_li2023_pipeline")
    src = ds.io_input(g, 440, 20, "Emotional speech", w=240, h=56)
    ds.side_notes(g, 440, 20, 240, 56, ["IEMOCAP, MOSI, MELD"])
    asr = ds.box(g, 420, 130, 280, 60, "4 pretrained ASR models", "pre", "lock")
    ds.side_notes(g, 420, 130, 280, 60, ["Kaldi, wav2vec 2.0, Conformer, Whisper medium"])
    j = ds.dot(g, 560, 245)
    gold = ds.box(g, 460, 300, 200, 56, "Gold transcript", "io")

    wer = ds.box(g, 110, 300, 260, 56, "WER analysis", "asr")
    # The breakdown is the output of the analysis, so it sits below the block, level with the SER model.
    ds.table(g, 120, 430, 240, "WER broken down by", ["corpus", "part of speech", "word valence / arousal",
                                                      "utterance length", "emotion"])
    tab_top = g.raw(240, 430, 1, 1, "", "html=1;fillColor=none;strokeColor=none;")

    mix = ds.box(g, 750, 300, 260, 56, "Mix to WER 5% to 50%", "store")
    ds.side_notes(g, 750, 300, 260, 56, ["gold + Conformer output"])
    ser = ds.box(g, 750, 430, 260, 56, "Text SER: BERT + 2 BiLSTM", "new", "flame")
    ds.tensor(g, 1040, 430, 1, 4, "", "4 emotions", kind="pred")
    out = ds.box(g, 780, 560, 200, 50, "UA at each WER", "io")

    ds.arrow(g, src, asr, exit=(0.5, 1), entry=(0.5, 0))
    ds.arrow(g, asr, j, head=False, exit=(0.5, 1))
    ds.arrow(g, j, wer, "ASR transcripts", entry=(0.5, 0), points=[(240, 245)], label_pos=-0.2)
    ds.arrow(g, j, mix, "ASR transcripts", entry=(0.5, 0), points=[(880, 245)], label_pos=-0.2)
    ds.arrow(g, gold, wer, "reference", exit=(0, 0.5), entry=(1, 0.5))
    ds.arrow(g, gold, mix, exit=(1, 0.5), entry=(0, 0.5))
    ds.arrow(g, mix, ser, "test", exit=(0.5, 1), entry=(0.5, 0))
    ds.arrow(g, wer, tab_top, exit=(0.5, 1))
    ds.arrow(g, ser, out, exit=(0.5, 1), entry=(0.5, 0))
    # The SER model is trained once on gold text; only its test input changes with the WER level.
    ds.faded(g, lambda: ds.arrow(g, gold, ser, "train", exit=(0.5, 1), entry=(0, 0.5), points=[(560, 458)],
                                 label_pos=0.3))
    ds.legend(g, 110, 660, train_only=True)
    g.save(OUT)
    g.export(OUT)


def ent2024():
    """Shen et al. (ICASSP 2024), Sections 3.1-3.2 and 4.1. Both joint networks add encoder and predictor features
    and then apply a linear layer; the addition has no parameters, so one merge point feeds both linear layers.
    The paper gives no weights for combining the three losses, so no total-loss formula is drawn."""
    g = Fig("fig_ent2024")
    src = ds.io_input(g, 245, 20, "Audio", w=150)
    w2v = ds.box(g, 200, 120, 240, 56, "wav2vec 2.0 base", "pre", "lock")
    ds.op_label(g, 330, 200, "weighted sum of layers")
    enc = ds.box(g, 200, 240, 240, 56, "Encoder: LSTM", "new", "flame")
    pred = ds.box(g, 810, 240, 240, 56, "Predictor: LSTM", "new", "flame")
    # Tensors sit beside the vertical lines, below the mean-pool branches, so no line runs through a grid.
    ds.tensor(g, 242, 380, 5, 4, "T frames", "640 dims", row_side="left")
    ds.tensor(g, 944, 380, 5, 4, "U tokens", "640 dims")

    # Utterance-level emotion sits between the two streams: each is mean-pooled into the classifier,
    # whose output goes up, so the classifier path never crosses the transducer part below.
    pa = ds.dot(g, 320, 358)
    pb = ds.dot(g, 930, 358)
    cls = ds.box(g, 505, 330, 240, 56, "Utterance classifier", "new", "flame")
    out = ds.box(g, 545, 225, 160, 50, "Emotion", "io")

    bus = 500
    a = ds.dot(g, 320, bus)
    b = ds.dot(g, 930, bus)
    add = ds.dot(g, 625, bus)
    ds.op_label(g, 610, bus + 40, "add: T × U pairs", align="right")
    # One 640-dim vector per (frame, token) pair: the stack depth is the U axis.
    ds.tensor_stack(g, 645, bus + 50, 5, 4, "T frames", "640 dims", "U tokens")
    low = bus + 80
    c = ds.dot(g, 625, low + 70)
    joint = ds.box(g, 300, low + 110, 240, 56, "Joint network", "new", "flame")
    ejoint = ds.box(g, 710, low + 110, 240, 56, "Emotion joint network", "new", "flame")
    text_out = ds.box(g, 320, low + 220, 200, 50, "Transcript", "io")
    lat_out = ds.box(g, 710, low + 220, 240, 50, "Emotion lattice", "io")
    # The paper does not state the number of emotion classes, so the depth label carries no number.
    ds.tensor_stack(g, 975, low + 217, 5, 4, "T frames", "emotions", "U tokens")

    ds.arrow(g, src, w2v, exit=(0.5, 1), entry=(0.5, 0))
    ds.arrow(g, w2v, enc, exit=(0.5, 1), entry=(0.5, 0))
    ds.arrow(g, enc, pa, head=False, exit=(0.5, 1))
    ds.arrow(g, pred, pb, head=False, exit=(0.5, 1))
    ds.arrow(g, pa, cls, entry=(0, 0.5))
    ds.arrow(g, pb, cls, entry=(1, 0.5))
    ds.op_label(g, 345, 336, "mean pool")
    ds.op_label(g, 905, 336, "mean pool", align="right")
    ds.arrow(g, cls, out, exit=(0.5, 0), entry=(0.5, 1))
    ds.arrow(g, pa, a, head=False)
    ds.arrow(g, pb, b, head=False)
    ds.arrow(g, a, add, head=False)
    ds.arrow(g, b, add, head=False)
    ds.arrow(g, add, c, head=False)
    ds.arrow(g, c, joint, entry=(0.5, 0), points=[(420, low + 70)])
    ds.arrow(g, c, ejoint, entry=(0.5, 0), points=[(830, low + 70)])
    ds.arrow(g, joint, text_out, exit=(0.5, 1), entry=(0.5, 0))
    ds.arrow(g, ejoint, lat_out, exit=(0.5, 1), entry=(0.5, 0))
    # The predictor reads the tokens already written: the transcript loops back to it around the right side,
    # below the lattice loss so the loop never crosses a training arrow. The node sits on the loop itself,
    # so it reads as the model's own output, not a separate input.
    prev = ds.box(g, 1060, low + 100, 180, 50, "Previous tokens", "io")
    ds.arrow(g, text_out, prev, exit=(0.5, 1), entry=(0.5, 1), points=[(420, low + 420), (1150, low + 420)])
    ds.arrow(g, prev, pred, exit=(0.5, 0), entry=(0.5, 0), points=[(1150, 190), (930, 190)])

    def train_part():
        l_cls = ds.box(g, 515, 120, 220, 50, "Cross-entropy loss", "warn")
        l_rnnt = ds.box(g, 40, low + 220, 220, 50, "Transducer loss", "warn")
        l_lat = ds.box(g, 720, low + 330, 220, 50, "Lattice loss", "warn")
        ds.arrow(g, out, l_cls, exit=(0.5, 0), entry=(0.5, 1))
        ds.arrow(g, text_out, l_rnnt, exit=(0, 0.5), entry=(1, 0.5))
        ds.arrow(g, lat_out, l_lat, "max pool", exit=(0.5, 1), entry=(0.5, 0))

    ds.faded(g, train_part)
    ds.legend(g, 20, low + 470, train_only=True)
    g.save(OUT)
    g.export(OUT)


def salmonn():
    g = Fig("fig_salmonn")
    src = ds.io_input(g, 330, 20, "Audio", w=150)
    j = ds.dot(g, 405, 125)
    wh = ds.box(g, 150, 180, 240, 56, "Whisper-Large-v2 encoder", "pre", "lock")
    bt = ds.box(g, 420, 180, 240, 56, "BEATs encoder", "pre", "lock")
    ds.tensor(g, 188, 262, 5, 4, "T frames", "1280 dims", row_side="left")
    ds.tensor(g, 552, 262, 5, 4, "T frames", "768 dims")
    jn = ds.dot(g, 405, 400)
    # Both encoders run at 50 Hz, so frame t of one lines up with frame t of the other and the
    # concatenation stacks their features: same column colour = same frame in all three grids.
    ds.op_label(g, 393, 466, "concat per frame", align="right")
    ds.tensor(g, 417, 420, 5, 4, "", "1280 dims")
    ds.tensor(g, 417, 476, 5, 4, "T frames", "768 dims")
    ds.tensor(g, 558, 420, 0, 8, "", "2048 dims")
    qf = ds.box(g, 285, 600, 240, 56, "Window-level Q-Former", "new", "flame")
    llm = ds.box(g, 285, 740, 240, 56, "Vicuna-13B", "pre", "lock")
    lora = ds.box(g, 610, 740, 120, 56, "LoRA", "new", "flame")
    prompt = ds.box(g, 20, 740, 180, 56, "Text prompt", "io")
    out = ds.box(g, 315, 880, 180, 56, "Text answer", "io")

    ds.arrow(g, src, j, head=False, exit=(0.5, 1))
    ds.arrow(g, j, wh, entry=(0.5, 0), points=[(270, 125)])
    ds.arrow(g, j, bt, entry=(0.5, 0), points=[(540, 125)])
    ds.arrow(g, wh, jn, head=False, exit=(0.5, 1), points=[(270, 400)])
    ds.arrow(g, bt, jn, head=False, exit=(0.5, 1), points=[(540, 400)])
    ds.arrow(g, jn, qf, entry=(0.5, 0))
    ds.arrow(g, qf, llm, "audio tokens", exit=(0.5, 1), entry=(0.5, 0))
    ds.arrow(g, prompt, llm, exit=(1, 0.5), entry=(0, 0.5))
    ds.arrow(g, lora, llm, exit=(0, 0.5), entry=(1, 0.5))
    ds.arrow(g, llm, out, exit=(0.5, 1), entry=(0.5, 0))
    ds.legend(g, 20, 980)
    g.save(OUT)
    g.export(OUT)


def salmonn_qformer():
    """Zoom on the window-level Q-Former: three windows stand for the ~88 of a 30 s clip."""
    g = Fig("fig_salmonn_qformer")
    clear = "html=1;fillColor=none;strokeColor=none;"
    wx = [300, 380, 460]
    wins = []
    for k, x in enumerate(wx):
        ds.tensor(g, x, 60, 3, 4, "17 frames", "2048 dims" if k == 0 else "", row_side="left", first=3 * k)
        g.text(x - 20, 30, 82, 20, f"window {k + 1}", 12, ds.TENSOR_INK)
        wins.append(g.raw(x, 60, 42, 94, "", clear))
    qf = ds.box(g, 290, 220, 230, 56, "Window-level Q-Former", "new", "flame")
    ds.tensor(g, 150, 220, 1, 4, "", "learned query", row_side="left", kind="pred")
    q = g.raw(150, 220, 14, 56, "", clear)

    # The same query and weights serve every window, so each window yields exactly one vector.
    toks = []
    for k, x in enumerate(wx):
        ds.tensor(g, x + 14, 360, 1, 4, "", "", kind="pooled")
        toks.append(g.raw(x + 14, 360, 14, 56, "", clear))
    ds.op_label(g, 300, 377, "1 vector per window", align="right")
    ds.tensor(g, 560, 360, 3, 4, "", "", kind="pred")
    txt = g.raw(560, 360, 42, 56, "", clear)
    ds.op_label(g, 612, 377, "prompt tokens")
    prompt = ds.box(g, 660, 220, 160, 56, "Text prompt", "io")
    j = ds.dot(g, 465, 470)
    llm = ds.box(g, 345, 540, 240, 56, "Vicuna-13B", "pre", "lock")
    ds.op_label(g, 477, 490, "concat as one sequence")

    for k, w in enumerate(wins):
        ds.arrow(g, w, qf, exit=(0.5, 1), entry=((wx[k] + 21 - 290) / 230, 0))
        ds.arrow(g, qf, toks[k], exit=((wx[k] + 21 - 290) / 230, 1), entry=(0.5, 0))
    ds.arrow(g, q, qf, exit=(1, 0.5), entry=(0, 0.5))
    ds.arrow(g, prompt, txt, "embedding", exit=(0.5, 1), entry=(0.5, 0), points=[(740, 330), (581, 330)])
    ds.arrow(g, toks[1], j, head=False, exit=(0.5, 1), points=[(401, 470)])
    ds.arrow(g, txt, j, head=False, exit=(0.5, 1), points=[(581, 470)])
    ds.arrow(g, j, llm, entry=(0.5, 0))
    ds.legend(g, 20, 640)
    g.save(OUT)
    g.export(OUT)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cai2021()
    mf_aed_aec()
    mir()
    li2023()
    li_bell_lai2022()
    salmonn()
    salmonn_qformer()
