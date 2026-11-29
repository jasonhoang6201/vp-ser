"""One slide per paper named on the "Four approaches" slide: figure, IEMOCAP results, limitations.

Every number comes from the paper's own tables; the table and section are listed in flow.md.
The title is the paper's name (shortened the same way as on the "Four approaches" slide), so it
uses a smaller size than the deck's 32pt topic titles to stay on one line.
"""
import os

from pptx_kit import *  # noqa: F401,F403

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures')
SECTION = 'Part 1. Background'
TOP, BOT, RIGHT = 1.95, 6.85, 12.62
ROW, SIZE = 0.36, 14
TITLE_SIZE = 24


def _fig(name):
    return os.path.join(FIG, name + '.svg'), os.path.join(FIG, name + '_hi.png')


def _figure(s, name, aspect, max_w):
    """Largest fit inside the body height and max_w, centered vertically. Returns its right edge."""
    h = BOT - TOP
    w = h * aspect
    if w > max_w:
        w, h = max_w, max_w / aspect
    pic_svg(s, *_fig(name), 0.667, TOP + (BOT - TOP - h) / 2, w=w)
    return 0.667 + w


def _limits_h(items):
    return 0.55 + 0.34 * len(items)


def _limits(s, x, w, items):
    """Mauve card pinned to the bottom of the body; one line per item."""
    h = _limits_h(items)
    y = BOT - h
    rect(s, x, y, w, h, TINT[MAUVE], None, r=0.06)
    text(s, x + 0.25, y + 0.1, w - 0.5, 0.35, 'Limitations', size=14, bold=True, color=MAUVE)
    bullets(s, x + 0.25, y + 0.48, w - 0.5, h - 0.55, items, size=13, space=4)


def _fit_row(y, n_rows, limits):
    """Row height that makes a table starting at y end 0.4 in above the limitations card (0.1 in is the
    gap grid() leaves under the header)."""
    return (BOT - _limits_h(limits) - 0.4 - y - 0.1) / n_rows


def _head(s, x, y, w, spec):
    text(s, x, y, w, 0.32, spec, size=14, bold=True, color=GREY)
    return y + 0.4


def _table(s, x, y, widths, rows, hi=None, color=TEAL, row_h=ROW, size=SIZE):
    aligns = ['l'] + ['r'] * (len(widths) - 1)
    colors = {(hi, c): color for c in range(len(widths))} if hi else None
    return grid(s, x, y, widths, rows, row_h=row_h, size=size, head_size=12, aligns=aligns,
                bold_rows=(hi,) if hi else (), colors=colors)


def li2023(s):
    # An analysis paper: the same four ASR models run on three corpora, so tables carry the slide.
    limits = ['SER model reads text only, audio is not used',
              'WER levels are simulated by mixing transcripts, not real ASR outputs']
    row = _fit_row(TOP + 0.4, 5, limits)
    _head(s, 0.667, TOP, 6.6, 'WER of each ASR model (%)')
    _table(s, 0.667, TOP + 0.4, [2.7, 1.3, 1.3, 1.3],
           [['ASR model', 'IEMOCAP', 'MOSI', 'MELD'], ['Kaldi', '36.8', '40.9', '58.5'],
            ['wav2vec 2.0', '32.7', '35.4', '57.8'], ['Conformer', '27.1', '30.1', '52.1'],
            ['Whisper medium', '12.3', '17.3', '34.8']], hi=4, row_h=row, size=17)
    x2 = 7.8
    _head(s, x2, TOP, RIGHT - x2, 'ASR WER on IEMOCAP, by emotion label (%)')
    _table(s, x2, TOP + 0.4, [RIGHT - x2 - 1.3, 1.3], [['Emotion', 'WER'], ['Angry', '22.8'], ['Happy', '38.9'],
           ['Neutral', '36.3'], ['Sad', '29.5']], hi=2, color=MAUVE, row_h=row, size=17)
    _limits(s, 0.667, RIGHT - 0.667, limits)


def cai2021(s):
    x0 = _figure(s, 'fig_cai2021_mtl', 865.92 / 552.0, 6.9) + 0.4
    w = RIGHT - x0
    limits = ['Shared encoder: lower WER can cost WA',
              'Needs human transcripts for the CTC loss',
              'Reports WA only, on 10 folds split by speaker']
    y = _head(s, x0, TOP, w, 'IEMOCAP, 10-fold, one speaker left out')
    _table(s, x0, y, [w - 2.5, 1.4, 1.1], [['Weight of CTC loss', 'WA (%)', 'WER'],
           ['0, SER only', '71.66', '0.9981'], ['0.001', '73.97', '0.2233'], ['0.01', '76.34', '0.2007'],
           ['0.1', '78.15', '0.1929'], ['1', '77.35', '0.1877']], hi=4, row_h=_fit_row(y, 6, limits), size=15)
    _limits(s, x0, w, limits)


def ent2024(s):
    x0 = _figure(s, 'fig_ent2024', 881.04 / 761.04, 5.8) + 0.35
    w = RIGHT - x0
    limits = ['FENT lowers WER but also lowers UA',
              'ASR on frozen wav2vec 2.0 base: 26.47% WER',
              'Baselines in the WER table report WA only']
    y = _head(s, x0, TOP, w, 'IEMOCAP, 5-fold, one session left out')
    _table(s, x0, y, [w - 2.85, 0.95, 0.95, 0.95],
           [['Model', 'WA (%)', 'UA (%)', 'WER (%)'], ['e2e-ASR, CTC', '68.60', '–', '35.70'],
            ['wav2vec 2.0 + co-attention', '63.40', '–', '32.70'], ['RNN-T, emotion tag', '58.20', '–', '26.70'],
            ['ENT', '72.43', '73.88', '26.47'], ['FENT', '71.84', '72.37', '25.99']], hi=4,
           row_h=_fit_row(y, 6, limits), size=15)
    _limits(s, x0, w, limits)


def mf_aed_aec(s):
    x0 = _figure(s, 'fig_mf_aed_aec', 1056.96 / 790.08, 6.2) + 0.35
    w = RIGHT - x0
    limits = ['Needs human transcripts to build error labels',
              'AED, AEC dropped at test time: errors remain']
    y = _head(s, x0, TOP, w, 'IEMOCAP, 5-fold, one session left out, UA (%)')
    lw = w * 0.5
    rw = w - lw - 0.3
    # Both tables share the row height of the longer one so their rows line up.
    row = _fit_row(y, 6, limits)
    _table(s, x0, y, [lw - 0.65, 0.65], [['Model', 'UA'], ['HuBERT, audio', '69.8'], ['BERT, human text', '67.7'],
           ['BERT, ASR text', '66.4'], ['Both, human text', '75.5'], ['Both, ASR text', '75.2']], row_h=row)
    _table(s, x0 + lw + 0.3, y, [rw - 0.65, 0.65], [['Ablation', 'UA'], ['MF-AED-AEC', '79.3'],
           ['Without AED', '77.8'], ['Without AEC', '78.2'], ['Without fusion', '77.4']], hi=1, row_h=row)
    _limits(s, x0, w, limits)


def li_bell_lai2022(s):
    x0 = _figure(s, 'fig_li_bell_lai2022', 924.0 / 761.04, 6.2) + 0.35
    w = RIGHT - x0
    limits = ['Audio branch uses MFCC only',
              'Word-level CTC decoder gives 32.7% WER',
              'Reports WA only; does not say how folds are split']
    y = _head(s, x0, TOP, w, 'IEMOCAP, 5-fold, WA (%)')
    _table(s, x0, y, [w - 3.2, 1.6, 1.6], [['Added to MFCC', 'Concatenation', 'Co-attention'],
           ['Human transcript', '63.5', '64.9'], ['ASR hidden state', '58.7', '59.1'], ['ASR text', '59.4', '60.3'],
           ['Hidden state + text', '62.2', '62.9'], ['Hierarchical fusion', '', '63.4']], hi=5,
           row_h=_fit_row(y, 6, limits), size=15)
    _limits(s, x0, w, limits)


def salmonn(s):
    x0 = _figure(s, 'fig_salmonn', 521.04 / 711.12, 6.2) + 0.6
    w = RIGHT - x0
    limits = ['SER is one of 12 tasks, below the specialist model',
              'LoRA may make the LLM forget some text knowledge',
              'Tested on Session 5 only, with plain accuracy']
    y = _head(s, x0, TOP, w, 'SER: IEMOCAP, train on Sessions 1 to 4, test on Session 5')
    _table(s, x0, y, [w - 4.5, 1.5, 1.5, 1.5],
           [['Task', 'Before activation tuning', 'After activation tuning', 'Specialist model'],
            ['SER, accuracy', '0.63', '0.69', '0.81'], ['WER, LibriSpeech clean (%)', '2.1', '2.1', '2.2'],
            ['WER, LibriSpeech other (%)', '4.9', '4.9', '5.1'], ['WER, GigaSpeech (%)', '9.1', '10.0', '9.2']],
           hi=1, row_h=_fit_row(y, 5, limits), size=15)
    _limits(s, x0, w, limits)


SLIDES = [('ASR and Emotional Speech: A Word-Level Investigation', 'Li et al.  |  Interspeech 2023', li2023),
          ('Speech Emotion Recognition with Multi-Task Learning', 'Cai et al.  |  Interspeech 2021', cai2021),
          ('Emotion Neural Transducer for Fine-Grained SER', 'Shen et al.  |  ICASSP 2024', ent2024),
          ('MF-AED-AEC: SER by Fusion, ASR Error Detection and Correction', 'He et al.  |  ICASSP 2024',
           mf_aed_aec),
          ('Fusing ASR Outputs in Joint Training for SER', 'Li, Bell, Lai  |  ICASSP 2022', li_bell_lai2022),
          ('SALMONN: Towards Generic Hearing Abilities for LLMs', 'Tang et al.  |  ICLR 2024', salmonn)]


def add(deck, notes):
    for title, meta, draw in SLIDES:
        s = deck.slide(SECTION, title)
        for sh in s.shapes:
            if sh.has_text_frame and sh.text_frame.text == title:
                for r in sh.text_frame.paragraphs[0].runs:
                    r.font.size = Pt(TITLE_SIZE)
                    r.font.italic = True
                sh.top = Emu(int(1.02 * 914400))
        text(s, 0.667, 1.47, 10.9, 0.35, meta, size=15, color=TEAL)
        draw(s)
        notes(s)
