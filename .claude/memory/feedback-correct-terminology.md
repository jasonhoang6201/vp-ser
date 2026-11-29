---
name: feedback-correct-terminology
description: Khi dạy, chủ động sửa thuật ngữ người dùng nói sai/nói nôm; dùng thuật ngữ chuyên ngành, giữ tiếng Anh nếu ngành không dịch
metadata:
  type: feedback
---

Trong lúc học, khi người dùng diễn đạt bằng từ nôm hoặc sai thuật ngữ, chỉ ra thuật ngữ đúng (ví dụ
"ô" thì là frequency bin, "bảng đếm" thì là phổ/spectrum). Giữ tiếng Anh cho những từ ngành không dịch
(frame, bin, formant, spectrogram, Mel, filterbank...).

**Why:** 2026-10-31 người dùng nói: "trong quá trình học, chú ý sửa các thuật ngữ cho tôi, tôi muốn khi
nói chuyện thì dùng đúng thuật ngữ chuyên ngành, có thể là tiếng anh nếu từ đó k dịch ra tiếng việt bao giờ".

Cùng ngày, người dùng chỉnh thêm: không bắt buộc tiếng Anh; từ nào nói tiếng Việt mềm mỏng, tự nhiên được thì
nói tiếng Việt, chỉ giữ tiếng Anh khi tiếng Việt nghe gượng hoặc ngành không dịch. Ví dụ: "dịch 10 ms" hoặc
"shift 10 ms" đều được; "hop length 10 ms" nghe cứng.

2026-11-07, khi học GMM, người dùng nói: "tôi không muốn gọi tên các khái niệm bằng những từ ẩn dụ, liên hệ,
ví dụ như quả đồi, có thể gọi là vùng hay là từ nào đó chuyên ngành".

2026-11-29, khi soạn kịch bản thuyết trình: thuật ngữ giữ tiếng Anh cho tự nhiên ("Bài toán chính là speech
emotion recognition, gọi tắt là SER", không viết "bài toán nền là nhận diện cảm xúc"). Hành động của model khi
ra output thì dùng "đoán" ("word mà ASR đoán sai", "đoán emotion"), không dùng "nhận sai", "nhận dạng", "predict".

**How to apply:** mỗi câu trả lời, nếu người dùng dùng từ nôm thì thêm một dòng ngắn "Thuật ngữ:" sửa lại.
Bản thân mình luôn gọi khái niệm bằng thuật ngữ: "Gaussian", "phân phối", "vùng mật độ cao", "cụm (cluster)",
"harmonics", "spectral envelope"; không dùng "quả đồi", "quả chuông", "đám mây", "răng lược", "mái nhà" làm tên.
Ví von vẫn được dùng để giải thích, nhưng chỉ trong một câu riêng mở đầu bằng "Ví von:", và các câu sau quay lại
dùng thuật ngữ. Liên quan: [[feedback-walkthrough]], [[feedback-no-forward-refs]].
