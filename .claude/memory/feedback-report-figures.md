---
name: feedback-report-figures
description: Report/slide: kiến trúc vẽ bằng draw.io theo style ảnh mẫu (pastel, viền đậm cùng màu, mũi tên nét đứt), kết quả để bảng
metadata:
  type: feedback
---

Report IEEE và slide (2026-11-14):
- Kiến trúc phải có hình. Vẽ bằng draw.io theo style ảnh mẫu người dùng gửi: box bo góc, nền pastel, viền đậm cùng
  màu, chữ đậm, phụ đề nghiêng; mũi tên nét đứt, đầu mở, nhãn nằm giữa đường; khung xám nhạt bao hệ thống; hình người
  cho actor; hình trụ cho kho dữ liệu.
- Block chỉ ghi tên, không ghi mô tả dưới tên. Phần diễn giải viết trong bài, không nhét vào hình. Không vẽ khung lớn
  bao cả hệ thống. Không dùng emoji (không hợp report nộp thầy): icon SVG đơn sắc trong huy hiệu tròn nền trắng ở góc
  block, ổ khóa = frozen, ngọn lửa = trọng số được cập nhật (gộp fine-tune và train from scratch, phân biệt trong text);
  Hình chỉ cho biết component nào dùng sẵn (frozen) và cái nào train/fine-tune; "training only", fine-tune với train
  from scratch khác nhau ra sao thì diễn giải trong report, không đánh dấu trên hình. Icon có màu (ổ khóa xanh, ngọn
  lửa cam), viền huy hiệu cùng màu. Legend chỉ có 2 icon, nhãn ngắn: "frozen", "trained / fine-tuned".
- Màu block chỉ để dễ nhìn và gom nhóm (tím input/output, xanh model pretrain, trắng module thêm, vàng fusion, xám kho
  dữ liệu), **không chú thích màu** trong legend.
- Input là "Audio" (biểu tượng sóng âm), không vẽ hình người. Một đường ra từ input rồi mới tách nhánh tại một chấm.
- Hình luồng chạy chỉ ghi kích thước tensor (dùng ký hiệu như T) và công thức; không ghi giá trị ví dụ ("e.g. 2.4 s",
  xác suất mẫu, câu transcript mẫu) hay hyper-parameter (16 kHz, ≤ 192 tokens): những thứ đó viết trong bài.
- Cần 2 loại hình: tổng quan chỉ gồm các module (high-level), và hình luồng chạy trên một ví dụ, có ghi kích thước hay
  phép tính.
- Kết quả trình bày bằng bảng, không vẽ biểu đồ.
- Sườn report lấy từ bài cũ `~/Desktop/nlp-ck/overleaf_nlp_ck/main.tex` (ACL), có cải thiện; người dùng nói bài đó
  không phải tốt nhất.

**Why:** người dùng muốn người đọc nhìn là biết hệ có những module nào; số liệu thì so sánh bằng bảng dễ hơn.
**How to apply:** toàn bộ quy ước đã đưa vào skill research-paper ("Style B" trong `references/figure-style.md`,
helper `scripts/drawio_system.py`, mẫu `examples/eaasr/figures.py`, ảnh mẫu `assets/figure-refs/06-07`), kèm checklist
6 mục phải soát trên PNG trước khi báo xong. Script của project: `paper-review/figures/make_arch_figures.py`; sửa kiến
trúc thì sửa script rồi chạy lại để export PNG. Liên quan: [[feedback-output-style]].

Cập nhật 2026-11-28 (thay mục "training only không đánh dấu trên hình" ở trên):
- Phần chỉ dùng lúc train vẽ **mờ** (`ds.faded`), legend "faded: used only in training". Chú thích của module dùng
  lúc inference phải rõ.
- Hình luồng: kích thước tensor vẽ bằng **lưới ô có ngoặc nhọn và nhãn có đơn vị** ("T frames", "768 dims"), không
  ghi ℝ. Một bảng màu chung: tô theo cột (mỗi cột một frame), sọc đủ màu cho vector đã gộp, tô theo hàng (mỗi hàng một
  lớp) cho output dự đoán. Không legend màu, không ⋯ ⋮, mọi lưới cao bằng nhau.
- Phép toán không tham số (sum, mean, concat) ghi cạnh mũi tên, không vẽ thành block.
- Người dùng muốn brainstorm phương án trước khi sửa hình theo hướng mới, và xem thử nhiều phương án trong một PNG.
Chi tiết ở mục "Tensor, phép toán và phần chỉ dùng lúc train" của `figure-style.md`.

Cập nhật 2026-11-29:
- Thích diagram sinh động: hình minh họa nhỏ đặt cạnh mũi tên (heatmap cho MFCC, lưới tensor), không nhét vào block.
- Hidden state theo layer vẽ kiểu **layer chồng layer** (chồng lưới lệch như giấy, `layer_stack`/`tensor_stack`);
  lấy một layer thì 2 màu: các layer xanh nhạt, layer được lấy vàng. Không dùng mạng neuron hay thanh layer trong block.
  Encoder vẫn là block thường; mỗi output có một chồng lưới cạnh mũi tên của nó (chồng "middle layer" vàng ở giữa,
  chồng "final layer" vàng ở lưới cuối). Đã thử cho chồng lưới thay block encoder, người dùng không chọn.
- Một model pretrained dùng cho hai việc (encoder + CTC decoder của wav2vec2) thì gom trong khung nét đứt mang tên model.
- Nhãn trên các đường song song cùng độ cao, cùng phía; danh sách dài thì vẽ bảng; chỉ ghi note thật cần thiết.
- Block trống thì giãn node ra cho đều, không để khoảng trống lớn ở một cột.
- Chữ/hình chú thích hai bên một đường cách đường đều nhau; mọi chồng lưới có đủ nhãn (T frames, dims, layers);
  chồng gọn (4 lưới, 5 cột). Hình mẫu đã duyệt: `paper-review/figures/fig_li_bell_lai2022.png` (cũng là
  `assets/figure-refs/09-paper-layer-stack.png` trong skill). Script hình paper nền:
`paper-review/figures/make_paper_figures.py`. Slide dùng `<tên>.svg` + `<tên>_hi.png` (scale 4), report dùng bản PNG
copy trong `paper-review/report/figures/`.
