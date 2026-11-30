---
name: feedback-report-wording
description: Văn phong và format report LaTeX - như paper Interspeech/ICASSP; bullet có nhãn đậm, không in nghiêng, không keywords, claim yếu thì "argue/can"
metadata:
  type: feedback
---

Report LaTeX (paper-review/report/main.tex) viết theo cách các paper SER/ASR ở Interspeech, ICASSP thường viết.

- Không văn nói, không ví von: "reach the classifier", "the damage grows", "hears", "beats", "costs", "struggle",
  "push BERT to trust". Dùng: "propagate to", "degrades as WER increases", "outperforms", "causes the largest drop".
- Cũng không học thuật gượng: "relative informativeness varies", "its training stalled". Dùng cách paper hay
  viết: "how much each vector should contribute depends on the utterance", "barely improved".
- Một câu một ý; không nối hai ý không đối lập bằng "but". Gọi thẳng tên (text, audio) thay vì từ trừu tượng
  ("modality").
- Người dùng đã duyệt giữ (đừng đổi sang văn nói): "the text vector is sufficient", "expressed mainly in the
  acoustics", "carries it forward to the next step", "performs below specialist models", "is increased by",
  "is often insufficient", "gives an LLM audio input". Mức trang trọng vừa phải là ok; chỉ đổi khi nghe gượng rõ.
- Viết tắt phổ biến (ASR, SER, WER, LLM, UA, WA) dùng thẳng, không viết đầy đủ; UA vẫn giữ một câu định nghĩa.
- Liệt kê thì dùng bullet có nhãn in đậm, không "The first… The second…". Introduction liệt kê đủ 4 hướng như
  Background, mỗi bullet: cách làm + gap.
- Toàn bài không nêu tên tác giả ("Li et al.", "Gao et al."), kể cả Background, caption và bảng: gọi bằng tên
  method/hệ ("Two-stage finetuning", "Word-level analysis", "A later benchmark") + cite.
- Claim từ paper khác nếu paper chỉ lập luận, không đo, thì viết "argue", "can", không khẳng định chắc. Dẫn chứng
  bằng số phải đúng điều kiện (Cai: chỉ khi weight CTC vượt 0.1 thì WA mới giảm).
- Background mỗi paper: Results là 2–3 ý chính rút ra, không số; Limitations là bullet (ý rời, không từ nối thì
  không viết thành đoạn). Brainstorm bản nháp với người dùng trước khi viết lại.
- Đoạn flow dùng mẫu "The output of X contains <thông tin> and is fed into Y"; không "X feeds Y", không mệnh đề
  "whose output vectors carry …".
- Không ghi "frozen" khi chỉ mô tả (mặc định là giữ nguyên); chỉ ghi "finetuned"/"trained". "Frozen" chỉ giữ khi
  nó là lý do của điều khác hoặc ở mục "Trained and frozen parts".
- Số đếm thực nghiệm viết chữ số cho dễ đọc (10 folds, 5 sessions, 3 epochs); "two tasks", "two branches" giữ chữ.
- Không viết đoạn "rào trước" cho paper mà Introduction, bảng hoặc đoạn sau đã nêu, trừ khi thật cần.
- Phần mô tả từng paper không chèn câu bình luận so với hệ mình ("closest to our protocol"); so sánh để ở bảng và
  đoạn Implications.
- Đoạn paper mới nằm ngay sau danh sách Limitations thì thêm `\medskip` phía trước cho tách khỏi paper trước.
- Method chỉ nêu dùng gì và vì sao; bỏ chi tiết ngành tự biết (số layer turbo, 50 fps, softmax ra xác suất). Brainstorm
  bản nháp trước khi viết lại một đoạn.
- Không dùng ngoặc "(...)" cho ý phụ, số hay ví dụ: viết thành mệnh đề, dấu phẩy hoặc dấu hai chấm, hoặc bỏ nếu
  thừa (809M parameters đã có trong bảng). Ngoặc chỉ giữ cho định nghĩa viết tắt (AED), đơn vị (\%) trong bảng/caption
  và (left)/(right) trong caption hình.
- Câu nêu số lượng rồi liệt kê thì dùng dấu hai chấm ("three inputs: the transcript, …"), không dùng dấu phẩy.
- Không in nghiêng; nhãn đoạn (Results., Limitations.) in đậm; không bôi đậm câu trong thân đoạn.
- Không có khối Keywords / Index Terms.
- Results/Analysis: văn nói kết luận rút ra từ bảng ("less than one point", "about 10% WER"), không đọc lại từng số
  đã có hoặc tính được từ bảng. Khi người dùng hỏi "có cần không / bớt được không" thì đưa bản nháp, chưa sửa file.
- Caption hình và bảng chỉ là một tên ngắn ("Architecture of our system.", "Ablation (\%)."); không giải thích luồng,
  ký hiệu, viết tắt hay điều kiện đo. Định nghĩa (W-F1, ΔUA, cột Gate) đưa vào đoạn Metrics hoặc đoạn văn dẫn bảng.
- Slide đã được người dùng verify: dùng làm nguồn đối chiếu số và claim của report. Đổi claim nào thì sửa đồng bộ
  report, slide (vá pptx), flow.md, script-background-problem.md và build_deck.py.

**Why:** 2026-11-29 người dùng góp ý lần lượt khi sửa report: abstract quá kỹ thuật, bỏ Index Terms, "the first
train" nghe kì, liệt kê thì dùng bullet, Results/Limitations in đậm, câu "tasks pull … favor ASR" chỉ là lý thuyết,
không chỉ có 2 hướng, không cần tên tác giả, viết tắt dùng thẳng, "k dùng diễn văn", rồi "có những từ thì prefer
dùng từ tự nhiên hơn … take best practice từ các paper cùng loại", và revert 7 cụm đã ổn.

**How to apply:** khi viết hoặc sửa report, mỗi câu tự hỏi "paper Interspeech có viết vậy không". Đã đưa vào skill
research-paper (`references/write.md`, mục "Report LaTeX theo dạng paper"). Liên quan:
[[feedback-abstract-no-numbers]], [[feedback-verify-before-report]], [[feedback-report-figures]].
