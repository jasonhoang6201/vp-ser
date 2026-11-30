---
name: feedback-abstract-no-numbers
description: Abstract của report viết bằng lời (vấn đề → gap → hướng giải quyết → phát hiện), không liệt kê số liệu
metadata:
  type: feedback
---

Abstract theo thứ tự vấn đề → gap → hướng giải quyết → phát hiện, nói bằng lời; số liệu bắt đầu từ phần Results.

**Why:** người dùng thấy các paper thường viết vậy (2026-11-16); đã kiểm: Whisper và Li et al. SLT 2024 không có số
trong abstract, còn wav2vec 2.0 có một hai số headline. Draft cũ liệt kê 8 con số nên bị chê.
Cập nhật 2026-11-29: abstract còn phải đơn giản, chỉ bài toán và kiến trúc chọn ở mức high-level, cộng một hai câu
phát hiện. Không tên model, không chi tiết kỹ thuật (frozen encoder, gated fusion, leave-one-session-out, WavLM), có
nhắc IEMOCAP vì là dataset chính. Brainstorm dàn ý với người dùng trước khi viết lại.

**How to apply:** report và slide tóm tắt của người dùng: không nhồi số vào abstract; nếu cần thì tối đa một số
headline ở cuối, và hỏi trước. Liên quan: [[feedback-report-figures]].
