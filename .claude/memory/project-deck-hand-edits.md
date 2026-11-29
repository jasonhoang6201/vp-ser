---
name: project-deck-hand-edits
description: eaasr-slides.pptx có chỉnh tay qua Google Slides mà build_deck.py không có; không rebuild toàn deck
metadata:
  type: project
---

`paper-review/slides/eaasr-slides.pptx` đã được người dùng chỉnh trực tiếp (qua Google Slides) và commit: chip tên paper ở slide 7 và 9 (Li 2023, Cai 2021, MF-AED-AEC, Li-Bell-Lai 2022, SALMONN, Shen 2024). `build_deck.py` không có các chỉnh này, nên chạy lại nó sẽ xóa mất. Ngày 2026-11-28 một lần rebuild đã làm mất chip, phải khôi phục từ bản commit rồi chỉ thay ảnh hình kiến trúc ở slide 10, 11.

**Why:** người dùng sửa nội dung slide ngoài script; rebuild ghi đè âm thầm.

**How to apply:** khi cần cập nhật hình hay chữ trong deck, mở pptx hiện có và vá đúng shape/ảnh cần đổi (python-pptx), không chạy `build_deck.py` cho cả deck. Muốn quay lại dùng script thì phải đưa các chỉnh tay vào `build_deck.py` trước và hỏi người dùng. Liên quan [[reference-research-kb]], [[feedback-report-figures]].
