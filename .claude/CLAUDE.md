# Project: Emotion-Aware Speech Recognition (bài cuối kì Voice Processing, thạc sĩ)

## Memory

Memory của project nằm trong repo để push GitHub và dùng trên nhiều máy:
`.claude/memory/`. Đọc `MEMORY.md` ở đầu mỗi session. Khi cần lưu memory mới, ghi
vào thư mục này (không ghi vào `~/.claude/projects/...`), mỗi file một fact, và thêm
một dòng vào `MEMORY.md`.

@memory/MEMORY.md

## Kiến thức research

- `.claude/research/papers.md`: kho paper, dataset, metric, phát hiện chính (có link).

Khi người dùng muốn đi sâu một phần, đọc `papers.md` trước, rồi bổ sung research mới
vào đúng file đó (hoặc tạo file con trong `.claude/research/`) để giữ làm reference.

## Output

Bản mới nhất để trình bày và nộp:

- `paper-review/slides/eaasr-slides.pptx`: deck thuyết trình (dựng bằng `build_deck.py`, flow ở `flow.md`).
- `paper-review/report/main.tex`: report LaTeX.

File HTML để xem (trang học `paper-review/demo/`, scene clip `video-pipeline/scenes/`) đặt ở
thư mục project, ngoài `.claude/`. `.claude/` chỉ chứa memory và research.
