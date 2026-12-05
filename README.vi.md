[English](README.md) | **Tiếng Việt**

# FS5D AI Training

Huấn luyện model phân loại ảnh lỗi dùng cho chức năng **AI đề xuất type** của FS5D Data Viewer (tab Library): từ 6
kênh ảnh `.bin` của lỗi máy quét ISRA FS5D, model đề xuất target type cho từng lỗi, và trả lời "Uncertain" (chưa chắc
chắn) khi độ tin cậy chưa đủ.

Dữ liệu huấn luyện là các thư viện lỗi tạo bằng tab Library của FS5D Data Viewer (một thư mục có `library.json` và mỗi
lỗi một file `.bin`). Kết quả là một thư mục model, nạp vào chương trình bằng nút **📂 Model…**.

## Cài đặt (một lần)

1. Cài **Python 3.12** từ python.org (đánh dấu *Add python.exe to PATH* và giữ *py launcher*).
2. Bấm đúp `setup.bat`. Script tạo môi trường ảo `.venv` và cài các gói trong `requirements.txt` (PyTorch cho CPU,
   ONNX, matplotlib).
3. Tuỳ chọn, để huấn luyện bằng card đồ hoạ trên Windows (AMD, Intel hoặc NVIDIA, qua DirectML): chạy `setup.bat gpu`
   thay cho bước 2. Không có bước này mọi thứ vẫn chạy được bằng CPU, chỉ chậm hơn.
4. `train.py` chọn thiết bị theo thứ tự: CUDA hoặc ROCm (bản PyTorch cho NVIDIA hoặc AMD, tự cài từ pytorch.org, chạy
   được cả trên Linux), DirectML, Vulkan (gói `torchvulkan`), cuối cùng là CPU. Dòng đầu tiên khi chạy cho biết thiết
   bị đang dùng.

### Cài đặt trên Linux (AMD dùng ROCm, NVIDIA dùng CUDA)

Mở terminal trong thư mục này:

```bash
chmod +x setup_linux.sh train.sh && ./setup_linux.sh
```

Script tự nhận card đồ hoạ (AMD → ROCm, NVIDIA → CUDA, không có → CPU; muốn chọn tay thì chạy
`./setup_linux.sh rocm|cuda|cpu`), cài Python bằng `sudo` (apt hoặc dnf), rồi tạo `.venv` với bản PyTorch mới nhất cho
card đó cùng các gói trong `requirements.txt`. Ngoài ra:

- AMD: thêm bạn vào nhóm `render` và `video` (sau đó đăng xuất rồi đăng nhập lại một lần). Card Radeon RX 6000 không
  thuộc dòng RX 6800 / 6900 được chạy như gfx1030 (`HSA_OVERRIDE_GFX_VERSION=10.3.0`, do `train.sh` đặt).
- NVIDIA: nếu chưa có driver chạy được thì cài bằng `ubuntu-drivers` (Ubuntu; khởi động lại rồi chạy lại script), và
  chọn bản PyTorch hợp với driver.
- Cuối cùng kiểm tra và in tên card mà PyTorch nhận được.

Sau đó huấn luyện bằng `./train.sh`, nhận cùng tuỳ chọn như `train.py` (ví dụ `./train.sh --folds 4`). Không chép
`.venv` của Windows sang Linux.

## Huấn luyện model

1. Chép một hoặc nhiều thư mục thư viện vào `data\`, ví dụ `data\Glass defect\library.json` + các file `.bin`.
2. Tuỳ chọn: kiểm tra dữ liệu trước:
   ```powershell
   .venv\Scripts\python.exe -I scan_library.py "data\Glass defect"
   ```
   Script liệt kê số ảnh theo target type, kích thước ảnh, các period, file hỏng, và máy quét đã phân loại các lỗi
   trong thư viện như thế nào.
3. Bấm đúp `train.bat` (hoặc chạy kèm tuỳ chọn, xem bên dưới).
4. Kết quả nằm trong `models\<ngày_giờ>\`:

   | File | Nội dung |
   |---|---|
   | `defect_model.onnx` | Model (khoảng 2 MB) |
   | `model.json` | Danh sách type, ngưỡng tin cậy của từng type, mô tả đầu vào, các chỉ số kiểm tra chéo |
   | `report.md` | Báo cáo: dữ liệu, precision và coverage theo type, ma trận nhầm lẫn |
   | `confusion.png`, `precision_coverage.png` | Biểu đồ của báo cáo |
   | `disagreements.png` | Các lỗi AI không đồng ý với nhãn, tin chắc nhất trước: một số có thể bị gán nhãn sai |
   | `oof_predictions.csv` | Dự đoán của từng ảnh bởi một model chưa từng thấy period của ảnh đó |
   | `weights.pt` | Trọng số PyTorch (chỉ dùng cho `check_onnx.py`) |

5. Chép cả thư mục `models\<ngày_giờ>\` sang máy chạy chương trình, rồi chọn nó trong tab Library bằng **📂 Model…**.

Tuỳ chọn của `train.bat` / `train.py`:

| Tuỳ chọn | Mặc định | Ý nghĩa |
|---|---|---|
| `--data DIR` | `data` | Thư mục chứa các thư mục thư viện |
| `--epochs N` | 30 | Số lượt huấn luyện qua toàn bộ dữ liệu |
| `--target-precision P` | 0.98 | Precision mà ngưỡng phải đạt (0.98 = 98% đề xuất được chấp nhận là đúng) |
| `--min-count N` | 30 | Type có ít ảnh hơn bị bỏ ra (model không bao giờ đề xuất type đó) |
| `--batch-size N` | 128 | Số ảnh mỗi bước huấn luyện. Giảm xuống (ví dụ 32) khi GPU báo hết bộ nhớ (card đồ hoạ 2–4 GB) |
| `--folds N` | 0 | Số lượt kiểm tra chéo: gộp các period thành N nhóm có số ảnh gần bằng nhau (0 = mỗi period một lượt). `--folds 4 --epochs 20` nhanh hơn khoảng 3 lần mà precision gần như không đổi |
| `--cpu` | | Huấn luyện bằng CPU kể cả khi có GPU |

## Model được kiểm tra như thế nào

Các script đo model theo đúng cách nó sẽ được dùng: trên một ngày sản xuất mà model chưa từng thấy.

- **Kiểm tra chéo theo period**: với mỗi period trong thư viện, một model huấn luyện trên các period còn lại dự đoán
  period đó. Với model đầu tiên (một thư viện, 6.712 ảnh, 5 type): đúng type 95,6% khi không dùng ngưỡng; dùng ngưỡng
  thì precision 98,9% với coverage 89,8%.
- **Ngưỡng theo từng type**: từ các dự đoán đó, mỗi type nhận ngưỡng tin cậy thấp nhất mà ít nhất `--target-precision`
  số đề xuất được chấp nhận là đúng (cần ít nhất 10 đề xuất). Dưới ngưỡng, đề xuất hiện là Uncertain và lỗi để người
  dùng tự xếp. Type nào không đạt được mục tiêu thì không bao giờ được chấp nhận (ngưỡng lớn hơn 1). Các period chỉ có
  một type không được dùng để chọn ngưỡng.
- **Coverage** trong báo cáo = tỷ lệ lỗi nhận được đề xuất chắc chắn.
- Sau đó model cuối cùng được huấn luyện trên toàn bộ ảnh.

## Dữ liệu mới, đổi tên type

- **Thêm dữ liệu**: thêm hoặc cập nhật các thư mục thư viện trong `data\` rồi chạy lại `train.bat`. Mỗi lần chạy tạo một
  thư mục `models\<ngày_giờ>\` mới; các model cũ vẫn dùng được.
- **Đổi tên hoặc gộp type**: chép `data\type_map.example.csv` thành `data\type_map.csv` rồi sửa (`old_name,new_name`;
  tên mới là `-` thì bỏ type đó). Bản thân các thư viện không bị thay đổi.
- **Đổi mục tiêu precision mà không huấn luyện lại**:
  ```powershell
  .venv\Scripts\python.exe -I rethreshold.py models\20261204_1328 --target-precision 0.99
  ```
  Ghi lại ngưỡng, `model.json` và báo cáo của thư mục model đó.
- **Kiểm tra model trên CPU** (tốc độ mỗi ảnh, so ONNX với PyTorch):
  ```powershell
  .venv\Scripts\python.exe -I check_onnx.py models\20261204_1328
  ```

## Chi tiết model

- Đầu vào: 6 kênh ảnh, cắt hoặc đệm quanh tâm thành 112 × 112 pixel ở độ phân giải gốc (phần đệm = mức xám nền của
  từng kênh), cùng kích thước ảnh (ln chiều rộng, ln chiều cao).
- Mạng: 4 khối tích chập (32, 64, 96, 128 bộ lọc, batch norm), global average pooling, đặc trưng kích thước, lớp
  fully connected 128 → số type; đầu ra softmax.
- Huấn luyện: AdamW, learning rate one-cycle, trọng số lớp (căn bậc hai của nghịch đảo tần suất), label smoothing 0.05,
  dịch ảnh ngẫu nhiên ±6 px và hệ số sáng 0.9–1.1 (không lật ảnh).
- ONNX (opset 13): đầu vào `image` f32 [n, 6, 112, 112] (mức xám gốc 0–255) và `size` f32 [n, 2], đầu ra `prob`
  f32 [n, số type]. Phần chuẩn hoá nằm trong model.

## Giấy phép

Copyright (c) 2026 seekeriama.

FS5D AI Training dùng **giấy phép kép (dual licensing)**:

- **Mã nguồn mở: [GNU GPL v3.0](LICENSE)** (GPL-3.0-only). Ai cũng được dùng miễn phí, kể cả dùng trong sản xuất
  ở công ty, được sửa và chia sẻ. Ai phân phối các script hoặc bản đã sửa phải công bố toàn bộ mã nguồn theo đúng
  GPL v3.0 và giữ thông tin bản quyền: không được đóng mã lại để bán như phần mềm độc quyền.
- **Giấy phép thương mại**: muốn dùng mã trong sản phẩm đóng (closed source), hoặc cần điều khoản khác GPL, liên hệ
  tác giả qua kutnt@duck.com.

Chỉ nhận đóng góp code khi người đóng góp đồng ý cho tác giả phát hành cả theo giấy phép thương mại, để giữ được
giấy phép kép.
