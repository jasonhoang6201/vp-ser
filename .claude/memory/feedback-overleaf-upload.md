---
name: feedback-overleaf-upload
description: Report LaTeX compile trên Overleaf; sau khi sửa thì liệt kê file cần upload, không nhắc "chưa compile"
metadata:
  type: feedback
---

Máy người dùng không có LaTeX; họ upload file lên Overleaf để compile và xem. Sau mỗi lần sửa report, đừng ghi "chưa
compile" nữa. Thay vào đó, liệt kê các file trong `paper-review/report/` đã đổi và cần upload lại (ví dụ `main.tex`,
`figures/fig_flow.png`, `refs.bib`).

**Why:** 2026-11-30 người dùng nói câu "chưa compile" là thừa, họ chỉ cần biết upload file nào.

**How to apply:** cuối mỗi lượt sửa report, ghi một dòng "Cần upload lên Overleaf: …" với đường dẫn tương đối trong
thư mục report. Liên quan: [[feedback-report-wording]].
