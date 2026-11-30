# Background và Problem

## Slide 3. Speech emotion recognition

Bài toán chính ở đây là speech emotion recognition, gọi tắt là SER: input là một đoạn speech, model trả về emotion của người nói.

Label có hai kiểu. Kiểu thứ nhất là categorical label, theo các basic emotion; ví dụ IEMOCAP thường dùng bốn class neutral, happy, angry, sad, và bài của em cũng dùng bốn class này. Kiểu thứ hai là dimensional label: valence là emotion tiêu cực hay tích cực, arousal là người nói bình tĩnh hay kích động.

SER được ứng dụng trong call center để phát hiện khách hàng đang bực, trong mental health monitoring, voice assistant, education và driver monitoring.

## Slide 4. History of SER

SER đã đi qua bốn giai đoạn.

Những năm 2000 là hand-crafted feature: MFCC, pitch, energy, rồi đưa vào GMM, HMM hay SVM. Sau đó có feature set chuẩn GeMAPS để các nhóm so sánh được với nhau.

Từ khoảng 2014 là deep learning: CNN và LSTM học feature trực tiếp từ spectrogram hoặc raw audio, không cần tự thiết kế feature nữa.

Từ 2020 là các self-supervised model như wav2vec 2.0 và WavLM, pre-train trên rất nhiều unlabeled speech, rồi dùng làm encoder cho SER. Đây là nền của hầu hết các hệ hiện nay.

Từ 2024 là audio LLM như SALMONN hay Qwen2-Audio: một model nghe audio và trả lời bằng text, trong đó có trả lời câu hỏi về emotion.

Hệ của em thuộc giai đoạn ba: dùng pre-trained encoder.

## Slide 5. Three sources of emotion

Emotion trong một utterance đến từ ba nguồn.

Thứ nhất là acoustic, tức là cách nói: pitch, loudness, speaking rate, voice quality, spectrum như MFCC. Audio-only SER khai thác nguồn này.

Thứ hai là lexical, tức là nói gì. Muốn có nguồn này phải có transcript, từ ASR hoặc human transcript. Text-only SER khai thác nguồn này.

Thứ ba là context, tức là những gì đã nói trước đó: các turn trước và phản ứng của người đối diện. Conversational SER khai thác nguồn này.

Nếu đi thẳng từ waveform qua MFCC rồi ra emotion thì chỉ dùng nguồn thứ nhất. Hệ của em dùng cả ba nguồn.

## Slide 6. Datasets and metrics

Ba dataset dùng nhiều nhất là IEMOCAP, hội thoại do diễn viên đóng; MSP-Podcast, natural speech lấy từ podcast; và MELD, lời thoại cắt từ phim Friends. Ngoài ra còn RAVDESS, CREMA-D, EmoDB, và với tiếng Việt có VLSP 2025, làm cả ASR lẫn SER.

Về metric: WER là tỉ lệ word mà ASR đoán sai, càng thấp càng tốt. UA và WA đều là trung bình recall của các class, chỉ khác trọng số. UA lấy trung bình thường, mỗi class ngang nhau. WA lấy trung bình theo số sample của mỗi class, và con số này bằng đúng accuracy trên toàn tập test. Nên khi data bị lệch class, WA bị class đông kéo lên, còn UA thì không. F1 cân bằng giữa precision và recall.

Khi so các paper, em sẽ chỉ rõ mỗi paper báo UA hay WA, vì hai số này không đặt cạnh nhau được.

## Slide 7. Four approaches to emotion-aware ASR

Bài toán của em là vừa ra transcript vừa ra emotion. Các công trình gần đây đi theo bốn hướng.

Một là làm ASR robust với emotional speech, ví dụ Li và cộng sự ở Interspeech 2023.

Hai là một joint model làm cả ASR và SER, ví dụ Cai và cộng sự ở Interspeech 2021, và ENT của Shen và cộng sự ở ICASSP 2024.

Ba là chạy ASR trước rồi mới SER, đây là hướng của em, ví dụ MF-AED-AEC ở ICASSP 2024 và Li, Bell, Lai ở ICASSP 2022.

Bốn là audio LLM, một model sinh cả transcript lẫn emotion label, ví dụ SALMONN ở ICLR 2024.

Sáu slide tiếp theo, mỗi slide là một paper. Với mỗi paper em nói paper làm gì, architecture chạy ra sao, kết quả, component nào quan trọng và limitation.

## Slide 8. ASR and Emotional Speech: A Word-Level Investigation

Paper đầu tiên thuộc hướng 1. Đây là analysis paper, không đề xuất model mới. Tác giả hỏi hai câu: emotional speech làm ASR đoán sai nhiều hơn ở đâu, và lỗi ASR làm SER giảm bao nhiêu.

Họ làm ba bước. Bước một, chạy bốn ASR có sẵn, không finetune, là Kaldi, wav2vec 2.0, Conformer và Whisper medium, trên IEMOCAP, MOSI và MELD, để xem emotional speech khó với nhiều thế hệ ASR ra sao. Bước hai, chia WER theo loại word, theo độ dài câu và theo emotion label, để biết lỗi tập trung ở đâu. Bước ba, train một text-only SER model, gồm BERT và hai lớp BiLSTM, trên ground-truth transcript. Lúc test, họ trộn ground-truth transcript với các hypothesis sai của Conformer để tạo các mức WER từ 5% đến 50%, rồi xem SER giảm thế nào khi WER tăng.

Kết quả: trên IEMOCAP, Whisper có WER thấp nhất, 12.3%, Kaldi cao nhất, 36.8%. MELD khó nhất với mọi model, kể cả Whisper cũng 34.8%. Tính riêng theo emotion, câu happy bị đoán sai nhiều nhất, 38.9%, rồi neutral 36.3%, còn angry bị đoán sai ít nhất, 22.8%. Như vậy neutral không phải class dễ đoán đúng nhất; một phần là vì câu càng ngắn thì WER càng cao, mà neutral có nhiều câu ngắn hơn angry. Về SER, UA giảm khi WER tăng, và giảm mạnh nhất khi WER đi từ 15% lên 25%.

Kết luận của tác giả: lỗi ASR phụ thuộc vào emotion của câu, và với text-only SER thì vượt qua khoảng 15 đến 25% WER là SER giảm nhanh.

Limitation: SER model chỉ đọc text, không dùng audio, nên chưa biết khi có thêm audio thì lỗi ASR còn ảnh hưởng tới đâu; đây là câu hỏi em đo lại ở phần analysis. Và các mức WER là simulate bằng cách trộn transcript, không phải output thật của một ASR.

## Slide 9. Speech Emotion Recognition with Multi-Task Learning

Paper thứ hai thuộc hướng 2: một model học cả ASR và SER cùng lúc theo multi-task learning. Ý tưởng là học thêm ASR sẽ giúp model đoán emotion tốt hơn.

Đi theo hình. Audio vào wav2vec 2.0 base, được finetune, ra T frame, mỗi frame 768 dims. Đây là shared representation cho cả hai task.

Branch bên phải là SER: cộng tất cả frame lại thành một vector cho cả utterance, rồi qua SER head là một lớp FC, ra bốn emotion.

Branch bên trái vẽ mờ là ASR: ASR head là một lớp FC, ở mỗi frame đoán một trong 32 character, rồi so với ground-truth transcript bằng CTC loss. Branch này ép shared encoder phải giữ thông tin về nội dung lời nói.

Total loss bằng cross-entropy của SER cộng alpha nhân CTC loss; alpha quyết định task ASR được coi trọng bao nhiêu. Phần mờ chỉ dùng lúc train; lúc inference bỏ ASR branch, model chỉ nhìn audio và ra emotion.

Kết quả trên IEMOCAP, 10 fold, mỗi fold leave-one-speaker-out. Khi alpha bằng 0, tức là chỉ train SER, WA là 71.66%. Thêm ASR branch với alpha bằng 0.1, WA lên 78.15%, cao nhất, tăng khoảng 6.5 điểm. Alpha bằng 1 thì WER còn giảm nhưng WA giảm nhẹ xuống 77.35%.

Component quan trọng chính là ASR auxiliary task: tác giả kết luận train kết hợp ASR với SER tốt hơn train single task.

Limitation: hai task dùng chung một encoder nên có trade-off, alpha từ 0.1 lên 1 thì WER giảm nhưng WA cũng giảm. CTC loss cần human transcript. Và paper chỉ báo WA, chia 10 fold theo speaker, nên không đặt cạnh UA 5 fold theo session của em được.

## Slide 10. Emotion Neural Transducer for Fine-Grained SER

Paper thứ ba cũng thuộc hướng 2, nhưng ASR ở đây là transducer, loại ASR sinh token theo thời gian. Tác giả tận dụng cấu trúc của transducer để đoán emotion ở từng vị trí trong câu, tức là fine-grained SER, chứ không chỉ một label cho cả utterance.

Đi theo hình. Audio vào wav2vec 2.0 base, frozen; họ lấy weighted sum của các layer vì mỗi layer giữ một loại thông tin khác nhau.

Bên trái, encoder LSTM biến audio thành T frame, mỗi frame 640 dims; đây là phía acoustic.

Bên phải, predictor LSTM nhận các previous token đã sinh ra trước đó, và cho ra U token, mỗi token 640 dims; đây là phía linguistic, tức là model đã viết được gì.

Ở giữa phía trên, mean pool cả hai phía rồi vào utterance classifier, ra emotion cho cả câu. Đây là output dùng trong bảng kết quả.

Tiếp theo, cộng hai phía ở mọi cặp frame t và token u, được tensor T nhân U nhân 640. Mỗi ô nghĩa là: tại frame t, khi đã sinh được u token.

Branch bên trái, joint network đọc tensor này và ra transcript như một transducer bình thường; token vừa sinh được đưa vòng về predictor.

Branch bên phải, emotion joint network đọc cùng tensor và ra emotion lattice, tức là emotion score ở từng ô T nhân U. Dataset chỉ có utterance-level label, nên lúc train họ dùng lattice max pooling: chọn ô có probability cao nhất cho label đúng rồi tính lattice loss.

Ba loss vẽ mờ chỉ dùng lúc train: cross-entropy cho utterance-level emotion, transducer loss cho transcript và lattice loss cho emotion lattice.

Kết quả trên IEMOCAP, 5 fold, leave-one-session-out: ENT đạt WA 72.43, UA 73.88 và WER 26.47%. So với các joint ASR và SER baseline trong bảng, ENT có WA cao nhất và WER thấp hơn; ví dụ RNN-T gắn emotion tag vào transcript có WA 58.20 và WER 26.70. Trong ablation của tác giả, bỏ lattice loss thì UA giảm từ 73.88 xuống 71.76, còn WER gần như không đổi.

Component quan trọng là emotion lattice train bằng lattice max pooling: tác giả viết rằng fine-grained emotion modeling giúp cả utterance-level SER. Biến thể FENT tách riêng predictor cho blank thì WER giảm còn 25.99 nhưng UA cũng giảm còn 72.37.

Limitation: cải thiện ASR thì SER lại giảm, như FENT. ASR xây trên wav2vec 2.0 base frozen với LSTM một lớp nên WER còn 26.47%. Và bảng so WER chỉ có WA cho các baseline, nên mức tăng UA họ ghi trong bài không kiểm được từ bảng.

## Slide 11. MF-AED-AEC

Paper thứ tư thuộc hướng 3, ASR trước rồi SER, giống hướng của em. Vấn đề là ASR transcript có lỗi, làm SER dựa vào text bị sai. Cách của họ là fuse audio với text, và thêm hai auxiliary task dạy model đoán chỗ nào trong transcript bị sai.

Đi theo hình. Audio tách làm hai branch: bên trái là HuBERT base, được finetune, cho acoustic representation; bên phải là Whisper medium.en, frozen, sinh ra transcript.

Transcript đi qua BERT base, cũng finetune, ra text representation.

Cross-modal attention chạy hai chiều: audio làm query vào text, và text làm query vào audio, để mỗi modality lấy thông tin bổ sung từ modality kia.

Module MIR lấy phần modality-invariant, tức là thông tin chung của speech và text; phần chung này ít bị ảnh hưởng khi một bên có lỗi.

Sau đó concat các representation, average theo thời gian, qua classifier ra bốn emotion.

Phần mờ bên phải chỉ dùng lúc train. AED, ASR error detection, gán cho mỗi token của ASR transcript label KEEP, DELETE hay CHANGE; label có được bằng cách align với ground-truth transcript. AEC, ASR error correction, sinh lại word đúng cho những token CHANGE. Hai task này buộc BERT phải biết chỗ nào trong transcript đáng tin.

Kết quả trên IEMOCAP, 5 fold theo session, đo UA, với Whisper có WER 20.48%. Trước, chỉ ghép HuBERT với BERT trên ASR transcript được 75.2. Sau, full system được 79.3, tăng 4.1 điểm, và còn cao hơn ghép HuBERT với BERT trên ground-truth transcript, 75.5.

Ablation bỏ từng phần: bỏ fusion còn 77.4, giảm nhiều nhất; bỏ AED còn 77.8; bỏ AEC còn 78.2. Component nào cũng đóng góp, trong đó multimodal fusion quan trọng nhất.

Limitation: label của AED và AEC tạo bằng cách align với ground-truth transcript, nên train vẫn cần human transcript. Và lúc inference AED, AEC bị bỏ, transcript đưa vào vẫn là transcript sai; model chỉ học cách robust với lỗi chứ không sửa lỗi. Đây là paper có evaluation protocol gần với em nhất: cùng 5 fold theo session và cùng UA.

## Slide 12. Fusing ASR Outputs in Joint Training for SER

Paper thứ năm cũng thuộc hướng 3, nhưng ASR và SER được joint training. Câu hỏi của tác giả là nên lấy gì từ ASR cho SER: hidden state bên trong ASR, text output của ASR, hay cả hai.

Đi theo hình. Audio tách ba branch. Branch trái là MFCC, acoustic feature. Branch giữa lấy hidden state ở middle layer của wav2vec 2.0; tác giả chọn middle layer vì nó tốt nhất trong layer-wise analysis. Branch phải lấy text output của CTC decoder rồi đưa qua BERT.

Mỗi branch qua hai lớp BiLSTM và self-attention, ra vector 64 dims, để ba nguồn cùng kích thước.

Co-attention 1 fuse MFCC với hidden state trước, vì cả hai đều là thông tin acoustic. Co-attention 2 fuse kết quả đó với text. Đây là hierarchical fusion: acoustic trước, text sau. Cuối cùng FC và softmax ra bốn emotion.

Phần mờ là ASR loss, so output ASR với ground-truth transcript, để ASR được finetune tiếp trên emotional speech. Total loss là 0.2 nhân ASR loss cộng 0.8 nhân SER loss.

Kết quả trên IEMOCAP, 5 fold, đo WA. Chỉ dùng acoustic feature được 51.4%. Ghép acoustic với ASR text bằng concatenation được 59.4%. Full model, dùng cả hidden state lẫn text với hierarchical co-attention, được 63.4%, gần bằng khi dùng ground-truth transcript, 63.5% với concatenation và 64.9% với co-attention. Lưu ý WER của ASR ở đây là 32.7%.

Tác giả rút ra ba ý: co-attention tốt hơn concatenation ở mọi cấu hình; text output của ASR tốt hơn hidden state; và hierarchical fusion cả hai nguồn giúp giảm tác hại của lỗi ASR, đây là component quan trọng nhất trong đề xuất của họ.

Acoustic branch chỉ là MFCC, nhưng đây là lựa chọn có chủ ý: tác giả không tune để đạt SOTA mà muốn so vai trò của output ASR. Limitation: text lấy từ word-level CTC decoder nên WER cao, 32.7%. Và paper chỉ báo WA, không nói fold chia theo session hay random.

## Slide 13. SALMONN

Paper cuối thuộc hướng 4, audio LLM. SALMONN cho LLM khả năng nghe: một model làm được nhiều task về audio, trong đó có ASR và emotion recognition; muốn làm task nào thì đổi prompt.

Đi theo hình. Audio vào hai encoder frozen: Whisper-Large-v2 encoder mạnh về speech, BEATs mạnh về general audio như tiếng động hay nhạc. Dùng cả hai để model nghe được cả speech lẫn âm thanh nền.

Output hai encoder được concat theo từng frame thành 2048 dims.

Window-level Q-Former, phần được train, gom mỗi window khoảng 0.33 giây thành một audio token, để đổi audio thành chuỗi token mà LLM đọc được.

Vicuna-13B, frozen, đọc audio token cùng text prompt, ví dụ hỏi người nói đang có emotion gì. LoRA là phần nhỏ được train thêm để LLM thích nghi với audio; tổng phần trainable khoảng 33 triệu parameter. LLM trả lời bằng text.

Model train qua ba stage. Emotion recognition là một trong 12 task ở stage instruction tuning, train trên IEMOCAP session 1 đến 4, test trên session 5. Stage cuối là activation tuning: trước đó accuracy emotion là 0.63, sau đó lên 0.69, nhưng vẫn thấp hơn specialist model, 0.81. WER trên LibriSpeech ngang Whisper-Large-v2.

Component tác giả nhấn mạnh là activation tuning. Sau instruction tuning, model bị task over-fitting: gặp prompt mới vẫn trả lời như task đã học, chủ yếu là transcribe. Activation tuning sửa lỗi này để model làm được task mới.

Limitation: một model chung cho 12 task, emotion chỉ là một task, nên accuracy kém specialist model. Chính tác giả ghi rằng LoRA có thể làm LLM quên một phần kiến thức từ text. Và paper chỉ test trên session 5, đo accuracy thường, nên không so được với UA 5 fold của em.

## Slide 14. Task definition

Sau phần background, em đi vào bài toán của em.

Input là audio của một utterance. Output có hai thứ: transcript, đây là task ASR, đo bằng WER, càng thấp càng tốt; và emotion của người nói, một trong bốn class neutral, happy, angry, sad, đây là task SER, đo bằng UA, càng cao càng tốt.

Em chọn UA vì IEMOCAP bị class imbalance: neutral và happy nhiều sample hơn angry và sad. UA tính mỗi class ngang nhau, nên model không thể đạt điểm cao chỉ nhờ đoán đúng các class đông.

## Slide 15. Existing approaches and their limits

Từ các paper vừa rồi, có hai hướng chính cho bài toán này.

Hướng thứ nhất là một joint model cho cả hai task, như Cai và cộng sự hay ENT. Vấn đề là hai task dùng chung một network nên có thể đánh đổi nhau. Hai paper vừa xem cho thấy điều này: ở Cai, tăng alpha quá 0.1 thì WER giảm thêm nhưng WA giảm; ở ENT, FENT cải thiện WER nhưng UA giảm. Gao và cộng sự ở Interspeech 2023 lập luận rằng gradient của hai task có thể conflict, nhưng họ không đo trực tiếp.

Hướng thứ hai là cascade, chạy ASR trước rồi đoán emotion từ transcript, như Li, Bell, Lai hay MF-AED-AEC. Vấn đề là error propagation: lỗi của ASR truyền sang SER, và Li và cộng sự ở SLT 2024 cho thấy mức ảnh hưởng tùy vào WER. Các paper hướng này dùng ASR có WER khá cao, từ 20% đến 33%, nên khó tách được bao nhiêu điểm mất là do lỗi ASR.

Em đi theo hướng thứ hai, tách riêng hai model để không task nào kéo task kia xuống. Em dùng một ASR có WER thấp, và đo trực tiếp lỗi ASR làm mất bao nhiêu UA bằng cách thay ASR transcript bằng ground-truth transcript trong cùng một hệ.
