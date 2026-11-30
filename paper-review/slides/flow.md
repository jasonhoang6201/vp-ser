# Emotion-Aware Speech Recognition: flow trình bày (khoảng 15 phút)

Report: `paper-review/report/main.tex`. Chữ trên slide bằng tiếng Anh (cùng ngôn ngữ với report), lời nói bằng tiếng Việt.
Số liệu lấy từ `notebooks/PROGRESS.md` (đợt Whisper ASR, encoder turbo), trung bình 5 fold leave-one-session-out.
Part 1 (Background) để đầy đủ trên slide cho thầy xem; lời nói chỉ lướt, đi nhanh sang bài của mình.
Chữ trên slide viết đơn giản: không viết tắt (finetune, without), không để ý phụ trong ngoặc, hệ đầy đủ gọi là "Our system".

| # | Slide | Thời lượng | Cộng dồn |
|---|---|---|---|
| 1 | Title | 0:20 | 0:20 |
| 2 | Outline | 0:15 | 0:35 |
| 3 | Speech emotion recognition | 0:40 | 1:15 |
| 4 | History of SER | 0:40 | 1:55 |
| 5 | Three sources of emotion | 0:40 | 2:35 |
| 6 | Datasets and metrics | 0:40 | 3:15 |
| 7 | Four approaches to emotion-aware ASR | 0:40 | 3:55 |
| 8 | ASR and Emotional Speech: A Word-Level Investigation | 0:50 | 4:45 |
| 9 | Speech Emotion Recognition with Multi-Task Learning | 0:50 | 5:35 |
| 10 | Emotion Neural Transducer for Fine-Grained SER | 0:50 | 6:25 |
| 11 | MF-AED-AEC: SER by Fusion, ASR Error Detection and Correction | 0:50 | 7:15 |
| 12 | Fusing ASR Outputs in Joint Training for SER | 0:50 | 8:05 |
| 13 | SALMONN: Towards Generic Hearing Abilities for LLMs | 0:50 | 8:55 |
| 14 | Task definition | 0:40 | 9:35 |
| 15 | Existing approaches and their limits | 1:00 | 10:35 |
| 16 | System overview | 1:20 | 11:55 |
| 17 | System flow | 1:20 | 13:15 |
| 18 | Data and evaluation | 0:50 | 14:05 |
| 19 | Choosing the ASR model | 1:00 | 15:05 |
| 20 | Choosing the audio encoder | 0:45 | 15:50 |
| 21 | Ablation study | 1:10 | 17:00 |
| 22 | UA per test session | 0:30 | 17:30 |
| 23 | How ASR errors affect emotion | 1:00 | 18:30 |
| 24 | Recall of each class | 1:00 | 19:30 |
| 25 | Comparison with published systems | 1:10 | 20:40 |

---

### Slide 1. Title
**Trên slide**
- Emotion-Aware Speech Recognition with Separate ASR and Emotion Models
- Voice Processing, final project
- Tên, MSSV

**Lời nói**
"Em trình bày một hệ nhận diện lời nói có kèm cảm xúc. Hệ gồm hai model tách riêng: một model ASR và một model nhận diện cảm xúc. Em thực nghiệm trên IEMOCAP, chia 5 fold theo session."

**Nguồn**: report, Abstract.

---

### Slide 2. Outline
**Trên slide**
- Background, Problem, Method, Experiments, Analysis

**Lời nói**
"Bài đi qua năm phần: tổng quan về nhận diện cảm xúc từ giọng nói, vấn đề, phương pháp, thực nghiệm và phân tích."

**Nguồn**: report.

---

### Slide 3. Speech emotion recognition
**Trên slide**
- Two kinds of labels: categorical (basic emotions; IEMOCAP 4 classes), dimensional (valence, arousal)
- Applications: call centers, mental health monitoring, voice assistants, education, driver monitoring

**Lời nói**
"Nhận diện cảm xúc từ giọng nói, SER, nhận một đoạn giọng nói và trả về cảm xúc. Nhãn có hai kiểu: nhãn rời rạc theo các cảm xúc cơ bản, như bốn lớp em dùng, và nhãn liên tục: valence là cảm xúc tiêu cực hay tích cực, arousal là bình tĩnh hay kích động. SER được dùng trong tổng đài, theo dõi sức khỏe tâm thần, trợ lý ảo, giáo dục và giám sát tài xế."

**Nguồn**: Ekman 1992 (An argument for basic emotions); Russell 1980 (A circumplex model of affect); Schuller 2018, CACM (Speech emotion recognition: two decades in a nutshell, benchmarks, and ongoing trends).

---

### Slide 4. History of SER
**Trên slide**
- 2000s, hand-crafted features: MFCC, pitch, energy, classified by GMM, HMM or SVM. Ví dụ: GeMAPS
- 2014-2019, deep learning: CNN, LSTM learn features from spectrograms or raw audio
- 2020-2023, self-supervised models: pre-trained on unlabeled speech. Ví dụ: wav2vec 2.0, WavLM
- 2024-, audio LLMs: one model answers questions about speech, including emotion. Ví dụ: SALMONN, Qwen2-Audio

**Lời nói**
"SER đi qua bốn giai đoạn. Những năm 2000 dùng feature tự thiết kế như MFCC, pitch, năng lượng rồi đưa vào GMM, HMM hay SVM; sau đó có bộ feature chuẩn GeMAPS. Từ khoảng 2014, deep learning học feature trực tiếp từ spectrogram hay waveform. Từ 2020, các model self-supervised như wav2vec 2.0 và WavLM, train trên rất nhiều giọng nói không nhãn, trở thành nền cho SER. Từ 2024 có audio LLM trả lời được cả câu hỏi về cảm xúc. Hệ của em nằm ở giai đoạn ba: dùng encoder pre-trained."

**Nguồn**: Schuller, Rigoll, Lang, ICASSP 2003 (https://opus.bibliothek.uni-augsburg.de/opus4/frontdoor/index/index/year/2020/docId/76935); Schuller, Steidl, Batliner, Interspeech 2009 (https://www.isca-archive.org/interspeech_2009/schuller09_interspeech.html); Eyben et al., IEEE TAC 2016 (https://opus.bibliothek.uni-augsburg.de/opus4/38554); Han, Yu, Tashev, Interspeech 2014 (https://www.isca-archive.org/interspeech_2014/han14_interspeech.html); Trigeorgis et al., ICASSP 2016 (https://research.gold.ac.uk/17322); Mirsamadi, Barsoum, Zhang, ICASSP 2017 (https://dblp.uni-trier.de/rec/conf/icassp/MirsamadiBZ17.html); Pepino, Riera, Ferrer, Interspeech 2021 (https://www.isca-archive.org/interspeech_2021/pepino21_interspeech.html); SALMONN, ICLR 2024 (https://proceedings.iclr.cc/paper_files/paper/2024/hash/476ab8f369e489c04187ba84f68cfa68-Abstract-Conference.html); Qwen2-Audio, arXiv 2407.10759; emotion2vec, arXiv 2312.15185.

---

### Slide 5. Three sources of emotion
**Trên slide**
- Acoustic, how it is said: pitch, loudness, speaking speed; voice quality; spectrum such as MFCC. Used in audio-only SER
- Lexical, what is said: the words of the sentence; needs ASR or a manual transcript. Used in text-only SER
- Context, what came before: earlier turns; the other speaker's reaction. Used in conversational SER

**Lời nói**
"Cảm xúc nằm ở ba nguồn. Âm học: cao độ, độ lớn, tốc độ nói, chất giọng. Từ ngữ: nội dung câu nói. Ngữ cảnh: các câu trước trong hội thoại. Đi thẳng từ waveform qua MFCC rồi ra cảm xúc là chỉ dùng nguồn thứ nhất. Hệ của em dùng cả ba nguồn."

**Nguồn**: Eyben et al. 2016 (GeMAPS, feature âm học); Li et al. SLT 2024 (text từ ASR); Zhang và Poellabauer 2024, GenSEC (ngữ cảnh).

---

### Slide 6. Datasets and metrics
**Trên slide**
- Bảng dataset: IEMOCAP, MSP-Podcast, MELD (ngôn ngữ, kiểu giọng nói, quy mô, nhãn, nguồn)
- Metrics: WER, UA, WA, F1, mỗi cái một dòng giải thích

**Lời nói**
"Ba dataset hay dùng nhất: IEMOCAP là hội thoại do diễn viên đóng, MSP-Podcast là giọng tự nhiên từ podcast, MELD lấy từ phim Friends. Ngoài ra còn RAVDESS, CREMA-D, EmoDB, và tiếng Việt có VLSP 2025 làm cả ASR và SER. Metric: WER là tỉ lệ từ ASR nhận sai; UA là recall trung bình của các lớp, nên lớp ít mẫu được tính ngang lớp nhiều mẫu; WA là tỉ lệ câu đoán đúng; F1 cân bằng precision và recall."

**Nguồn**: Busso et al. 2008 (IEMOCAP); Lotfian và Busso, IEEE TAC 2019 (MSP-Podcast; 409 giờ theo bài corpus 2025, arXiv 2509.09791); Poria et al. ACL 2019 (MELD); Livingstone và Russo, PLoS ONE 2018 (RAVDESS); Cao et al. IEEE TAC 2014 (CREMA-D); Burkhardt et al. Interspeech 2005 (EmoDB); VLSP 2025 (https://aclanthology.org/2025.vlsp-1/).

---

### Slide 7. Four approaches to emotion-aware ASR
**Trên slide**
- 01 Robust ASR on emotional speech: chip Li et al. Interspeech 2023
- 02 Joint ASR + SER model: chip Cai et al. Interspeech 2021, chip Shen et al. (ENT) ICASSP 2024
- 03 ASR then SER (this work): chip He et al. (MF-AED-AEC) ICASSP 2024, chip Li, Bell, Lai ICASSP 2022
- 04 Audio LLMs: chip Tang et al. (SALMONN) ICLR 2024

**Lời nói**
"Riêng emotion-aware ASR có bốn hướng. Một là làm ASR chịu được giọng có cảm xúc, ví dụ Li và cộng sự ở Interspeech 2023. Hai là một model làm cả ASR và SER, ví dụ Cai và cộng sự ở Interspeech 2021 gắn thêm head CTC cho ASR cạnh bộ phân loại cảm xúc, và ENT của Shen và cộng sự ở ICASSP 2024 thêm nhánh cảm xúc vào một transducer. Ba là chạy ASR trước rồi đoán cảm xúc, hướng của em, ví dụ MF-AED-AEC ở ICASSP 2024 và Li, Bell, Lai ở ICASSP 2022 dùng output của ASR để nhận diện cảm xúc. Bốn là dùng audio LLM như SALMONN, sinh cả transcript lẫn nhãn cảm xúc."

**Nguồn**: `.claude/research/papers.md` mục 1 và 2; Li et al. Interspeech 2023 (arXiv 2305.16065); Cai, Yuan, Zheng, Huang, Church, Interspeech 2021 (https://unpaywall.org/10.21437%2FInterspeech.2021-1852); Shen et al. ICASSP 2024 (ENT, arXiv 2403.19224); He et al. ICASSP 2024 (MF-AED-AEC); Li, Bell, Lai, ICASSP 2022 (arXiv 2110.15684); SALMONN, ICLR 2024 (https://proceedings.iclr.cc/paper_files/paper/2024/hash/476ab8f369e489c04187ba84f68cfa68-Abstract-Conference.html).

---

### Slide 8. ASR and Emotional Speech: A Word-Level Investigation
**Trên slide**
- Title là tên paper (rút gọn giống chip ở slide 7), in nghiêng; dòng teal dưới title: Li et al. | Interspeech 2023
- Không có hình: paper chỉ chạy nhiều ASR rồi đánh giá, nên slide chỉ để bảng kết quả
- Bảng "WER of each ASR model (%)" (Table 1): Kaldi 36.8 / 40.9 / 58.5; wav2vec 2.0 32.7 / 35.4 / 57.8; Conformer 27.1 / 30.1 / 52.1; Whisper medium 12.3 / 17.3 / 34.8 (IEMOCAP / MOSI / MELD)
- Bảng "ASR WER on IEMOCAP, by emotion label (%)" (Table 5): WER tính riêng trên các câu của từng nhãn cảm xúc: Angry 22.8, Happy 38.9, Neutral 36.3, Sad 29.5
- Limitations (của cách đo paper dùng): SER model reads text only, audio is not used; WER levels are simulated by mixing transcripts, not real ASR outputs
- Ý UA giảm mạnh nhất khi WER từ 15% lên 25% chỉ nói, không đặt trên slide

**Lời nói**
"Paper đầu tiên thuộc hướng 1. Đây là paper phân tích: nhóm tác giả chạy bốn ASR có sẵn là Kaldi, wav2vec 2.0, Conformer và Whisper medium trên IEMOCAP, MOSI và MELD, rồi chia WER theo loại từ, theo valence và arousal của từ, theo độ dài câu và theo cảm xúc. Trên IEMOCAP, Whisper có WER thấp nhất, 12.3%, Kaldi cao nhất, 36.8%. Chia theo cảm xúc thì happy có WER cao nhất, 38.9%, rồi neutral 36.3%, còn angry thấp nhất, 22.8%; nghĩa là neutral không phải lớp dễ nhận nhất. Chênh lệch này còn lẫn với độ dài câu: angry có ít câu ngắn nhất, 44.8% câu tối đa 10 từ, trong khi neutral là 60.5%, mà câu càng ngắn thì WER càng cao. Paper không ghi bảng này của ASR nào, nhưng bài ICASSP 2022 cùng nhóm ghi đúng các số này cho wav2vec 2.0. Phần hai: họ train một model SER chỉ dùng text, BERT cộng hai lớp BiLSTM, trên transcript đúng của bốn session, rồi test trên transcript của session còn lại được trộn để có WER từ 5% đến 50%. UA giảm khi WER tăng, giảm mạnh nhất từ 15% đến 25%. Hạn chế của cách đo: model SER chỉ đọc text, không dùng audio, nên chưa biết khi có thêm audio thì lỗi ASR ảnh hưởng tới đâu; và các mức WER từ 5% đến 50% là tạo ra bằng cách trộn transcript đúng với các giả thuyết n-best của Conformer, không phải output thật của một ASR. Ngoài ra, paper chỉ phân tích, không đề xuất cách giảm lỗi, thí nghiệm SER chỉ làm trên IEMOCAP và số UA chỉ có trong hình. So với hệ của em: cách chia fold và metric giống, nhưng transcript là trộn nhân tạo, không phải output của một ASR như transcript 9.56% WER của em."

**Nguồn**: arXiv 2305.16065v2 (đã đọc HTML 2026-11-29). Table 1 (Section 4.1): WER theo corpus. Table 5 (Section 4.4): WER theo cảm xúc, paper không ghi ASR; Li, Bell, Lai ICASSP 2022 Table 1 ghi các số này là của wav2vec2-base-960h. Section 3: checkpoint (Kaldi LibriSpeech m13, wav2vec2-base-960h, ESPnet Conformer, Whisper medium). Section 4.6 và Figure 1: SER train trên ground truth 4 session, test session còn lại, WER 5% đến 50%, "steep drop between 15% and 25%", chỉ IEMOCAP "for brevity", báo unweighted accuracy; WER thấp lấy từ ground truth, WER cao thay bằng giả thuyết 30-best của Conformer. Venue Interspeech 2023 theo `.claude/research/papers.md`.

---

### Slide 9. Speech Emotion Recognition with Multi-Task Learning
**Trên slide**
- Trái: hình `fig_cai2021_mtl` (wav2vec 2.0 base, ASR head + CTC loss mờ vì chỉ dùng lúc train, SER head)
- Title là tên paper, in nghiêng; dòng teal dưới title: Cai et al. | Interspeech 2021
- Bảng theo trọng số CTC loss α: weighted accuracy và WER (0: 71.66 / 0.9981; 0.001: 73.97 / 0.2233; 0.01: 76.34 / 0.2007; 0.1: 78.15 / 0.1929; 1: 77.35 / 0.1877)
- Heading: IEMOCAP, 10-fold, mỗi fold bỏ ra một người nói
- Limitations: Shared encoder: lower WER can cost WA; Needs human transcripts for the CTC loss; Reports WA only, on 10 folds split by speaker

**Lời nói**
"Paper thứ hai thuộc hướng 2, một model cho cả hai task. Cai và cộng sự finetune wav2vec 2.0 base, gắn hai head lên cùng output: head ASR là một lớp FC ra 32 ký tự, train bằng CTC loss với transcript đúng; head SER cộng các frame lại rồi qua một lớp FC ra 4 cảm xúc, train bằng cross-entropy. Loss tổng là L bằng L_CE cộng alpha nhân L_CTC. Lúc test, nhánh ASR không dùng cho cảm xúc, nên model chỉ nhìn audio. Kết quả trên IEMOCAP, 10-fold, mỗi fold bỏ ra một người nói: khi alpha bằng 0, tức chỉ train cảm xúc, accuracy là 71.66%; alpha bằng 0.1 cho 78.15%, cao nhất; alpha bằng 1 thì WER còn giảm nhưng accuracy giảm nhẹ xuống 77.35%. Tức là học thêm ASR giúp nhận cảm xúc. Hạn chế của kiến trúc: hai task dùng chung một encoder nên phải đánh đổi, alpha từ 0.1 lên 1 thì WER giảm từ 0.1929 xuống 0.1877 nhưng WA giảm từ 78.15 xuống 77.35; và train cần transcript đúng cho CTC loss. Tác giả coi việc lúc test chỉ cần audio là ưu điểm. Về thí nghiệm: paper chỉ báo weighted accuracy, không báo UA; bảng so sánh với công trình trước trộn kết quả 5-fold và 10-fold, và tác giả lấy số cao hơn giữa UA và WA của các baseline, nên mức hơn khoảng 5% không so sánh công bằng hẳn. Hình 2 của paper cũng chỉ dùng một lần chạy. So với hệ của em: paper chia 10-fold theo người nói và báo WA, còn em chia 5-fold theo session và báo UA, nên 78.15 không đặt cạnh UA của em được; WER của head ASR là 0.1929, tức khoảng 19%, so với 9.56% của em."

**Nguồn**: Interspeech 2021, pp. 4508-4512, doi 10.21437/Interspeech.2021-1852 (đã đọc PDF ISCA 2026-11-29). Section 3.1: wav2vec 2.0, FC 32 ký tự, sum pooling, FC; Figure 1: "The inference phase discards the orange path". Eq. 3: L = L_CE + αL_CTC. Section 4.1: 5531 câu, 4 lớp, 10-fold leave-one-speaker-out, weighted accuracy; "we list whichever is higher between UA and WA, for those baselines in Table 3". Section 4.2: wav2vec-2.0-base. Table 3: baseline 5-fold và 10-fold, ours 78.15%. Table 4: α và acc/wer. Figure 2: "using one run".

---

### Slide 10. Emotion Neural Transducer for Fine-Grained SER
**Trên slide**
- Title là tên paper, "Speech Emotion Recognition" viết gọn thành SER để vừa một dòng, in nghiêng; dòng teal dưới title: Shen et al. | ICASSP 2024
- Trái: hình `fig_ent2024` (wav2vec 2.0 base đông cứng, weighted sum các layer → encoder LSTM 1 lớp; predictor LSTM 1 lớp nhận previous tokens, vẽ thành node Previous tokens nằm trên vòng từ output Transcript quay ngược về predictor; mean pool encoder và predictor → utterance classifier ra cảm xúc; cộng từng cặp frame t, token u thành tensor T × U × 640 → joint network ra transcript và emotion joint network ra emotion lattice, vẽ kèm tensor T frames × U tokens × emotions; ba loss chỉ dùng lúc train vẽ mờ)
- Bảng IEMOCAP, 5-fold, one session left out: e2e-ASR, CTC 68.60 / – / 35.70; wav2vec 2.0 + co-attention 63.40 / – / 32.70; RNN-T, emotion tag 58.20 / – / 26.70; ENT 72.43 / 73.88 / 26.47 (tô đậm); FENT 71.84 / 72.37 / 25.99 (WA / UA / WER)
- Limitations: FENT lowers WER but also lowers UA; ASR on frozen wav2vec 2.0 base: 26.47% WER; Baselines in the WER table report WA only

**Lời nói**
"Paper này cũng thuộc hướng 2, một model cho cả ASR và SER, nhưng dựa trên transducer thay vì CTC. Audio qua wav2vec 2.0 base đông cứng, lấy weighted sum các layer, rồi qua encoder LSTM một lớp. Predictor, cũng là LSTM một lớp, nhận các token model đã chép ra trước đó, nên trên hình có vòng từ Transcript quay về predictor; lúc train thì các token này lấy từ transcript đúng. Hai luồng được cộng ở mọi cặp frame t và token u: joint network sinh transcript như một transducer bình thường, còn emotion joint network sinh một lưới cảm xúc kích thước T nhân U, tức cảm xúc ở từng vị trí trong câu. Vì chỉ có nhãn cảm xúc cho cả câu, họ train lưới này bằng lattice max pooling: lấy điểm trong lưới có xác suất cao nhất cho nhãn đúng. Cảm xúc của cả câu thì lấy bằng mean pool encoder và predictor rồi qua một bộ phân loại. Trên IEMOCAP 5-fold, mỗi fold bỏ một session, ENT đạt WA 72.43, UA 73.88 và WER 26.47%. Biến thể FENT tách riêng predictor cho blank, WER giảm còn 25.99 nhưng UA cũng giảm còn 72.37, tác giả ghi là việc tách này làm SER theo câu giảm nhẹ. Đây chính là dòng ENT em so ở slide cuối. Hạn chế: cải thiện ASR thì SER lại giảm, như FENT; ASR dựa trên wav2vec 2.0 base đông cứng và LSTM một lớp nên WER còn 26.47%; và bảng so WER chỉ có WA cho các baseline, nên mức tăng UA họ ghi trong bài không kiểm được từ bảng. Paper cũng không ghi trọng số khi cộng ba loss."

**Nguồn**: arXiv 2403.19224v1 (đã đọc HTML 2026-11-29), ICASSP 2024 pp. 10111-10115. Section 4.1: wav2vec 2.0 Base frozen, weighted sum theo SUPERB, encoder và predictor LSTM 1 lớp hidden 640, joint network = cộng rồi linear, leave-one-session-out 5-fold, WA/UA/WER trung bình 5 fold. Section 3.1: emotion joint network trên lưới T × U. Section 3.2 và Eq. 4: lattice max pooling; mean pooling encoder và predictor + cross entropy cho cảm xúc theo câu. Section 3.3: FENT tách predictor cho blank. Table 1: ENT 72.43 / 73.88, FENT 71.84 / 72.37. Table 2: e2e-ASR 68.60 / 35.70, wav2vec 2.0 + co-attention 63.40 / 32.70, RNN-T emotion tag 58.20 / 26.70, ENT 72.43 / 26.47, FENT 71.84 / 25.99 (không có cột UA). Section 4.2: FENT "degrades its utterance-level SER performance slightly". Paper không ghi trọng số loss.

---

### Slide 11. MF-AED-AEC: SER by Fusion, ASR Error Detection and Correction
**Trên slide**
- Trái: hình `fig_mf_aed_aec` (HuBERT base, Whisper medium.en → BERT base, cross-modal attention, MIR, AED và AEC mờ vì chỉ dùng lúc train)
- Title là tên paper (rút gọn giống chip ở slide 7), in nghiêng; dòng teal dưới title: He et al. | ICASSP 2024
- Bảng baseline UA ("Both" là HuBERT + BERT): HuBERT audio 69.8; BERT human text 67.7; BERT ASR text 66.4; Both human text 75.5; Both ASR text 75.2
- Bảng ablation: MF-AED-AEC 79.3 (tô đậm); without AED 77.8; without AEC 78.2; without fusion 77.4
- Limitations (của kiến trúc): Needs human transcripts to build error labels; AED, AEC dropped at test time: errors remain

**Lời nói**
"Paper thứ ba thuộc hướng 3, ASR trước rồi SER, giống hướng của em. Audio đi qua HuBERT base; Whisper medium.en chép lời, transcript đi qua BERT base. Hai nguồn trộn bằng cross-modal attention theo hai chiều, rồi qua khối MIR để lấy phần thông tin chung giữa giọng và chữ. Điểm mới là hai task phụ lúc train: AED gán cho mỗi token của transcript ASR nhãn giữ, xóa hay sửa, nhãn lấy bằng cách căn với transcript đúng; AEC sinh từ đúng cho các token cần sửa. Loss tổng là L_emo cộng 0.1 nhân 3 L_AED cộng L_AEC. Trên IEMOCAP 5-fold, mỗi fold bỏ một session, Whisper có WER 20.48%. Hệ đầy đủ đạt UA 79.3%, hơn ghép HuBERT với BERT trên transcript ASR 4.1 điểm, và hơn cả khi dùng transcript đúng, 75.5%. Bỏ AED còn 77.8, bỏ AEC còn 78.2, bỏ khối fusion còn 77.4. Hạn chế của kiến trúc: nhãn giữ, xóa, sửa của AED và AEC tạo bằng cách căn transcript ASR với transcript đúng, nên train cần transcript đúng; và lúc inference AED và AEC bị bỏ, nên transcript đưa vào vẫn là transcript sai, model chỉ học được cách chịu lỗi chứ không sửa lỗi. Về thí nghiệm, paper chỉ thử trên IEMOCAP với một ASR. So với hệ của em: đây là paper có cách đánh giá gần nhất, cùng 5-fold theo session và cùng UA; khác ở transcript, Whisper medium.en của họ có WER 20.48%, của em là 9.56%."

**Nguồn**: arXiv 2401.13260v2 (đã đọc HTML 2026-11-29). Section 3.1: hubert-base-ls960, bert-base-uncased, cả hai finetune; γ = 3, β = 0.1. Section 3.3: whisper-medium.en, WER 20.48%. Section 2.7 và Eq. 17: Loss = Loss_emo + β(γLoss_d + Loss_e); "During the inference stage, the AED and AEC modules are excluded". Section 2.1, 2.3: nhãn từ human-annotated transcripts, căn LCS. Section 3.2: 5531 câu, 5-fold leave-one-session-out, UAR. Table 1: 69.8, 67.7, 66.4, 75.5, 75.2, 79.3. Table 2: 77.8, 78.2, 77.4. Paper gọi metric là UAR, cùng nghĩa với UA.
---

### Slide 12. Fusing ASR Outputs in Joint Training for SER
**Trên slide**
- Trái: hình `fig_li_bell_lai2022` (MFCC, hidden state lớp giữa của wav2vec2-base-960h, text ASR qua BERT, co-attention phân cấp, ASR loss mờ)
- Title là tên paper, "Speech Emotion Recognition" viết gọn thành SER để vừa một dòng, in nghiêng; dòng teal dưới title: Li, Bell, Lai | ICASSP 2022
- Bảng weighted accuracy, mỗi dòng là thứ ghép thêm vào MFCC, cột concatenation / co-attention: human transcript 63.5 / 64.9; ASR hidden state 58.7 / 59.1; ASR text 59.4 / 60.3; hidden state + text 62.2 / 62.9; hierarchical fusion 63.4
- Limitations: Word-level CTC decoder gives 32.7% WER; Reports WA only; does not say how folds are split

**Lời nói**
"Paper thứ tư cũng thuộc hướng 3, nhưng ASR và SER được train cùng nhau, loss là 0.2 nhân L_ASR cộng 0.8 nhân L_SER. ASR là wav2vec2-base-960h. Model lấy ba nguồn: MFCC cho âm học, hidden state lớp giữa của wav2vec 2.0, và transcript ASR đưa qua BERT. Mỗi nguồn qua hai lớp BiLSTM và self-attention, rồi trộn phân cấp bằng co-attention: MFCC với hidden state trước, sau đó với text. Trên IEMOCAP 5-fold, đo weighted accuracy: ghép MFCC với transcript đúng được 63.5% khi nối thẳng và 64.9% khi dùng co-attention; với transcript ASR, WER 32.7%, chỉ được 60.3%; dùng cả hidden state lẫn text với co-attention phân cấp được 63.4%, gần bằng dùng transcript đúng. Nhánh âm học chỉ là MFCC, nhưng đó là lựa chọn có chủ ý để so vai trò của output ASR, không phải hạn chế. Hạn chế của kiến trúc: text lấy từ decoder CTC mức từ nên WER cao, 32.7%; tác giả ghi hướng sau là thử decoder CTC mức ký tự hoặc hybrid để giảm vấn đề không khớp language model. Về thí nghiệm: chỉ báo weighted accuracy, chính tác giả nói kết quả không so trực tiếp được với công trình khác, và không tune tham số vì mục tiêu là phân tích vai trò của ASR. So với hệ của em: paper chỉ ghi 5-fold, không nói chia theo session hay ngẫu nhiên, báo WA thay vì UA, và transcript có WER 32.7% so với 9.56% của em."

**Nguồn**: arXiv 2110.15684v2 (đã đọc PDF 2026-11-29). Section 3.1: wav2vec2-base-960h, 5500 câu, 4 lớp. Table 1: WER W2V2 theo cảm xúc, chung 32.7%. Section 4.1, 4.2: MFCC max pooling, BERT, 2 BiLSTM + self-attention, co-attention phân cấp. Eq. 5: L = λL_ASR + (1 − λ)L_SER, λ = 0.2. Section 4.3: 5-fold CV, WA. Table 3: 63.5/64.9, 58.7/59.1, 59.4/60.3, 62.2/62.9/63.4. Section 5: "results are not directly comparable", "we did not focus on fine-tuning the model and parameters". Section 4.1: "word-level Connectionist Temporal Classification (CTC) decoder". Section 6: thử "character-level or hybrid CTC decoders to solve the language model mismatch problem".

---

### Slide 13. SALMONN: Towards Generic Hearing Abilities for LLMs
**Trên slide**
- Trái: hình `fig_salmonn` (Whisper-Large-v2 encoder và BEATs, ghép theo frame, window-level Q-Former, Vicuna-13B với LoRA)
- Title là tên paper (rút gọn giống chip ở slide 7), in nghiêng; dòng teal dưới title: Tang et al. | ICLR 2024
- Bảng Table 3(a): emotion accuracy 0.63 / 0.69 / 0.81; WER LibriSpeech clean 2.1 / 2.1 / 2.2; other 4.9 / 4.9 / 5.1; GigaSpeech 9.1 / 10.0 / 9.2 (trước, sau activation tuning, model chuyên biệt)
- Limitations: SER is one of 12 tasks, below the specialist model; LoRA may make the LLM forget some text knowledge; Tested on Session 5 only, with plain accuracy

**Lời nói**
"Paper cuối thuộc hướng 4, audio LLM. SALMONN đưa audio qua hai encoder đông cứng: encoder của Whisper-Large-v2 cho tiếng nói và BEATs cho âm thanh chung, ghép theo từng frame, rồi window-level Q-Former biến mỗi khoảng khoảng 0.33 giây thành một token cho Vicuna 13B. Chỉ Q-Former và LoRA được train, khoảng 33 triệu tham số. Train qua ba giai đoạn; nhận diện cảm xúc là một trong 12 task của giai đoạn instruction tuning, train trên IEMOCAP session 1 đến 4, test trên session 5. Giai đoạn cuối, activation tuning, để model làm được các task mới thay vì chỉ lặp lại các task đã học. Kết quả: accuracy cảm xúc từ 0.63 lên 0.69 sau activation tuning, vẫn thấp hơn model chuyên biệt của Wu và cộng sự năm 2021 là 0.81; WER LibriSpeech ngang Whisper-Large-v2. Hạn chế của kiến trúc: một model chung cho 12 task, cảm xúc chỉ là một task, nên accuracy cảm xúc kém model chuyên biệt; và chính tác giả ghi ở phụ lục rằng LoRA có thể làm LLM quên một phần kiến thức thông thường từ text. Về thí nghiệm: chỉ test trên session 5 và đo accuracy thường, nên không so được với UA 5-fold của em; paper cũng không báo WER trên IEMOCAP."

**Nguồn**: arXiv 2310.13289v2 (đã đọc HTML 2026-11-29). Section 4.1: Whisper-Large-v2 encoder, BEATs, Q-Former N = 1, L = 17 (khoảng 0.33 giây), Vicuna 13B, LoRA rank 8, khoảng 33M tham số train. Table 1: ER dùng IEMOCAP Session 1-4. Table 2: ER test IEMOCAP Session 5, metric Accuracy, tham chiếu Wu et al. 2021; ASR tham chiếu Whisper-Large-v2. Table 3(a): ER 0.63 / 0.69 / 0.81; ASR (2.1, 4.9, 9.1) / (2.1, 4.9, 10.0) / (2.2, 5.1, 9.2). Appendix B: LoRA có thể làm LLM "forget" kiến thức text.

---

### Slide 14. Task definition
**Trên slide**
- Input: audio of one sentence
- Output 1: transcript (ASR, WER, lower is better)
- Output 2: emotion, neutral, happy, angry or sad (SER, UA, higher is better)

**Lời nói**
"Bài toán của em nhận một câu nói và trả về hai thứ: nội dung lời nói, đo bằng WER, và cảm xúc của người nói, đo bằng UA."

**Nguồn**: report, Introduction và Setup.

---

### Slide 15. Existing approaches and their limits
**Trên slide**
- One model for both tasks: Cai et al. Interspeech 2021, Shen et al. (ENT) ICASSP 2024. Limitation: the two tasks share one network and can trade off against each other.
- ASR first, then emotion from the text: Li, Bell, Lai ICASSP 2022, He et al. (MF-AED-AEC) ICASSP 2024. Limitation: mistakes in the transcript lead to wrong emotions.

**Lời nói**
"Có hai hướng làm. Hướng thứ nhất dùng một model cho cả hai tác vụ, như Cai và cộng sự hay ENT của Shen và cộng sự. Hai tác vụ dùng chung một mạng nên có thể đánh đổi nhau: ở Cai, tăng weight của loss ASR quá mức tốt nhất thì WER giảm thêm nhưng WA giảm. Gao và cộng sự ở Interspeech 2023 lập luận rằng gradient của hai tác vụ có thể ngược chiều. Hướng thứ hai chạy ASR trước rồi đoán cảm xúc từ transcript, như Li, Bell, Lai hay MF-AED-AEC. Hướng này bị lỗi ASR truyền sang, và Li và cộng sự ở SLT 2024 cho thấy mức ảnh hưởng tùy vào WER. Em đi theo hướng thứ hai, tách hai model, và đo xem lỗi ASR thực sự tốn bao nhiêu."

**Nguồn**: Cai et al. Interspeech 2021; Shen et al. ICASSP 2024 (ENT); Gao et al. Interspeech 2023 (Introduction, gradient conflict); Li, Bell, Lai, ICASSP 2022 (arXiv 2110.15684); Li et al. SLT 2024 (Abstract); He et al. ICASSP 2024 (MF-AED-AEC).

---

### Slide 16. System overview
**Trên slide**
- Hình tổng quan (fig_overview, SVG)

**Lời nói**
"Audio đi vào hai nhánh song song. Nhánh trên là ASR module, Whisper large-v3-turbo đã finetune, cho ra transcript. Transcript cùng ba câu trước trong hội thoại đi vào RoBERTa-large để ra vector h text. Nhánh dưới là encoder của chính Whisper large-v3-turbo bản gốc, đóng băng, cho ra vector h audio. Như vậy cả hệ chỉ dùng một checkpoint Whisper. Gated fusion trộn hai vector theo trọng số học được, rồi classifier đoán cảm xúc. Hai auxiliary head chỉ dùng lúc train để nhánh nào cũng phải tự học được cảm xúc, tránh gate dồn hết về một nhánh."

**Nguồn**: report, Method.

---

### Slide 17. System flow
**Trên slide**
- Hình luồng (fig_flow, SVG), chiếm cả slide

**Lời nói**
"Đây là một câu đi qua model kèm kích thước tensor. Icon ổ khóa là phần đóng băng, icon ngọn lửa là phần được train. Whisper large-v3-turbo và RoBERTa-large được finetune; encoder Whisper turbo bản gốc đóng băng; layer weights, projection, gate, classifier và auxiliary heads train từ đầu. Encoder Whisper trả về 33 lớp, mỗi lớp 1280 chiều. Em lấy trung bình theo các frame thật, bỏ phần padding, rồi trộn 33 lớp bằng trọng số softmax học được và chiếu về 1024 chiều. Gate là softmax trên hai nhánh, z là tổng có trọng số. Loss gồm cross-entropy của z cộng hai loss phụ trên h text và h audio; auxiliary heads bị bỏ khi suy luận."

**Nguồn**: report, Method (Fig. 2, phương trình 1-2).

---

### Slide 18. Data and evaluation
**Trên slide**
- Bảng số câu theo session và lớp (5531 câu có nhãn trong 10039 câu)
- 5 folds, each tests on one session; validation set = 10% of training sessions, used to choose the best epoch

**Lời nói**
"IEMOCAP có 5 session, mỗi session 2 diễn viên. Em dùng 4 lớp chuẩn, gộp excited vào happy, được 5531 câu có nhãn. Các câu không có nhãn chỉ dùng làm ngữ cảnh. Mỗi fold để riêng một session làm test, nên người nói ở tập test chưa từng xuất hiện lúc train. Trong 4 session còn lại, em tách ngẫu nhiên 10% làm validation set để chọn epoch tốt nhất, phần còn lại để train. ASR cũng được finetune lại trong từng fold, nên transcript của tập test luôn đến từ một ASR chưa thấy session đó."

**Nguồn**: report, Data and Setup, Table II.

---

### Slide 19. Choosing the ASR model
**Trên slide**
- Bảng WER trước và sau finetune của SenseVoice-Small (234M) và Whisper large-v3-turbo (809M)
- Tag "chosen" ở dòng Whisper; pill: finetuning helps Whisper more (−3.63 vs −1.47)
- Card phải: bảng WER theo cảm xúc sau finetune, pill "happy is hardest for both"

**Lời nói**
"Đầu tiên em so hai ASR khi chưa finetune: SenseVoice tốt hơn, 11.20 so với 13.19, dù nhỏ hơn gần bốn lần. Sau khi finetune cả hai trên từng fold, Whisper giảm mạnh hơn, còn 9.56, thấp hơn SenseVoice 9.73 một chút. Vì vậy em chọn Whisper large-v3-turbo đã finetune. SenseVoice-Large có trong paper nhưng không được công bố weights, nên em dùng bản Small. Bảng phải: câu nói vui, phấn khích khó nhận dạng nhất với cả hai model, câu tức giận dễ nhất. Whisper thấp hơn ở mọi lớp trừ happy: có bốn câu test chỉ có tiếng cười hoặc tiếng thở, hai câu là happy, và Whisper lặp một từ đến hết độ dài cho phép. Bốn câu này cũng là lý do WER ở session 1 và 3 cao hơn các session khác."

**Nguồn**: report, Table III; PROGRESS.md; WER theo cảm xúc tính từ `results/iemocap/*_finetune*/metrics_test.json`; SenseVoice chỉ công bố bản Small (https://github.com/FunAudioLLM/SenseVoice, https://huggingface.co/FunAudioLLM/SenseVoiceSmall; arXiv 2407.04051); số tham số: file fp32 936 MB của SenseVoice-Small, Whisper turbo 809M.

---

### Slide 20. Choosing the audio encoder
**Trên slide**
- Bảng WavLM-large và Whisper large-v3-turbo encoder trong hệ đầy đủ: UA, WA, weighted F1, change in UA, audio gate weight (0.28, 0.51); tag "chosen" ở Whisper

**Lời nói**
"Giữ nguyên transcript Whisper và ngữ cảnh, em chỉ đổi encoder audio. Encoder Whisper turbo cao hơn WavLM ở cả ba metric, UA 81.17 so với 79.93. Gate cũng cho thấy điều này: với WavLM, model chỉ đặt 0.28 trọng số vào nhánh audio; với Whisper, con số là 0.51, tức là model tin nhánh audio nhiều hơn. Kết quả này cùng chiều với benchmark EmoBox. Vì encoder lấy từ đúng checkpoint turbo dùng cho ASR, cả hệ chỉ cần một model Whisper: bản finetune làm ASR, encoder bản gốc đóng băng làm nhánh audio."

**Nguồn**: report, Table IV; Ma et al. 2024 (EmoBox).

---

### Slide 21. Ablation study
**Trên slide**
- Bảng: Our system, Without audio, Without context, Without text; UA, WA, weighted F1, change in UA

**Lời nói**
"Em bỏ từng phần ra khỏi hệ đầy đủ. Bỏ text mất nhiều nhất, 8.57 UA. Bỏ ngữ cảnh mất 5.28. Bỏ audio mất 3.26. Phần nào cũng có đóng góp: text nhiều nhất, rồi ngữ cảnh, rồi audio."

**Nguồn**: report, Table V.

---

### Slide 22. UA per test session
**Trên slide**
- Bảng UA theo session cho Our system, WavLM encoder, Without audio, Without context, Without text

**Lời nói**
"Kết quả có ổn định qua các fold không? Hệ đầy đủ thắng bản bỏ audio, bản bỏ ngữ cảnh và bản bỏ text ở cả 5 session. Encoder Whisper thắng WavLM ở 4 trên 5 session, trừ session 5."

**Nguồn**: report, Table VII.

---

### Slide 23. How ASR errors affect emotion
**Trên slide**
- Bảng hệ đầy đủ với ba nguồn transcript: ground truth (WER 0, UA 81.89), Whisper finetune (9.56, UA 81.17, −0.72), SenseVoice finetune (9.73, UA 81.29, −0.60)

**Lời nói**
"Lỗi ASR tốn bao nhiêu? Em giữ nguyên hệ đầy đủ và chỉ đổi transcript. Với transcript đúng, WER bằng 0, hệ đạt 81.89. Với Whisper finetune, WER 9.56, hệ đạt 81.17, thấp hơn 0.72. Với SenseVoice finetune, WER 9.73, hệ đạt 81.29, thấp hơn 0.60. Nếu bỏ audio, chỉ dùng text và ngữ cảnh, thì text đúng được 78.57 so với 77.91 của transcript Whisper, mất 0.66 UA. Như vậy có hay không có audio, lỗi ASR ở mức WER khoảng 10% chỉ làm mất dưới một điểm UA, ít hơn nhiều so với phần audio đóng góp, 3.26, hay ngữ cảnh, 5.28. Hai transcript finetune chênh nhau 0.12 UA, nhỏ hơn nhiều so với độ dao động giữa các fold, nên UA không phân biệt được hai ASR; em chọn ASR theo WER, đúng tác vụ của nó."

**Nguồn**: report, Analysis; Table V; PROGRESS.md (đợt encoder turbo, `combined_gt_ctx_whisper_turbo*`); Li et al. 2024.

---

### Slide 24. Recall of each class
**Trên slide**
- Bảng recall theo lớp: Our system, Without audio, Without context, Without text
- Gate weight on audio: our system 0.51, without context 0.71, WavLM encoder 0.28

**Lời nói**
"Nhìn theo từng lớp: audio giúp nhiều nhất cho angry, tăng 7.4 recall. Ngữ cảnh giúp happy nhiều nhất, tăng 9.8, rồi angry, tăng 6.2. Lớp sad thay đổi ít nhất khi bỏ phần nào. Gate trong hệ đầy đủ đặt trung bình 0.51 trọng số vào audio. Khi bỏ ngữ cảnh, nhánh text yếu đi nên gate nghiêng hẳn sang audio, 0.71. Với WavLM, gate chỉ đặt 0.28 vào audio."

**Nguồn**: report, Table VI và Analysis.

---

### Slide 25. Comparison with published systems
**Trên slide**
- Bảng các hệ đã công bố: loại hệ, có dùng transcript, audio, ngữ cảnh, WER, UA

**Lời nói**
"Đây là các hệ đã công bố trên IEMOCAP bốn lớp. Cách chia dữ liệu, tập dev và metric khác nhau nên không so trực tiếp được. Trong nhóm có làm cả ASR, hệ của em có WER thấp nhất, 9.56, và UA 81.17. PL-Distill cao hơn về UA nhưng chỉ nhận diện cảm xúc từ audio, không ra transcript. Tóm lại: sau khi finetune, Whisper turbo đạt 9.56% WER; hệ đạt 81.17% UA và chỉ cần một model Whisper cho cả ASR và nhánh audio. Text đóng góp nhiều nhất, rồi ngữ cảnh, rồi audio; lỗi ASR ở mức này chỉ làm mất dưới một điểm UA. Hướng tiếp theo là thử trên giọng nói tự nhiên như MSP-Podcast."

**Nguồn**: report, Table I và Conclusion; Gao et al. 2023; Shen et al. 2024; Chen et al. 2025; He et al. 2024; Ma et al. 2024; Yang et al. 2026; Ueda et al. 2026.
