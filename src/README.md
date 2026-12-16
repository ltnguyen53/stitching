# Panorama Stitching — CPU Homography-only

## 1. Giới thiệu

Đây là phiên bản CPU tuần tự của hệ thống ghép hai ảnh thành panorama bằng **một ma trận Homography toàn cục**. Source code, benchmark và bộ kiểm thử trong thư mục này chỉ mô tả và thực thi pipeline Homography-only.

## 2. Quy trình xử lý

1. **Đọc ảnh:** nạp hai ảnh RGB và xác định ảnh tham chiếu A, ảnh cần biến đổi B.
2. **Image Resampling:** thay đổi kích thước theo working dimension, giữ nguyên tỷ lệ khung hình.
3. **Image Preprocessing:** chuyển ảnh sang grayscale và Gaussian smoothing.
4. **Feature Detection:** phát hiện keypoint bằng Multi-scale Harris Corner Detector.
5. **Feature Description:** tạo descriptor gradient 128 chiều và áp dụng RootSIFT normalization.
6. **Feature Matching:** tìm các cặp descriptor tương ứng bằng nearest-neighbor, Lowe ratio, kiểm tra hai chiều và lọc trùng.
7. **Spatial Validation Split:** chia matching thành tập training và validation theo phân bố không gian; tập validation không được dùng khi fit Homography.
8. **Homography Estimation:** ước lượng phép biến đổi B → A bằng RANSAC.
9. **Homography Validation:** đo số điểm hợp lệ, số điểm nhất quán, consistency ratio, RMSE, median và P90 trên tập validation độc lập.
10. **Projective Warp:** tính canvas chung và inverse-warp hai ảnh bằng Homography; nội suy pixel bằng bilinear sampling.
11. **Exposure Compensation:** ước lượng và áp dụng hiệu chỉnh độ sáng có giới hạn từ vùng overlap.
12. **Dynamic Programming Seam Finding:** tìm đường seam chi phí thấp trong vùng overlap dựa trên khác biệt màu, gradient, cạnh và ranh giới overlap.
13. **Multi-band Blending:** hòa trộn vùng lân cận đường seam bằng Gaussian/Laplacian pyramids.
14. **Crop:** cắt theo bounding box nội dung hợp lệ và giữ toàn bộ pixel hợp lệ.
15. **Quality Gate:** đánh giá bằng validation Homography độc lập và xác nhận panorama đầu ra.

## 3. Yêu cầu môi trường

- CMake 3.18 trở lên.
- Trình biên dịch hỗ trợ C++17.
- Thư viện JPEG.
- Python 3 (chỉ cần cho benchmark và các script dữ liệu).
- Các gói Python: `numpy`, `Pillow`, `pandas`, `matplotlib`.

Cài các gói Python:

```bash
python -m pip install -r requirements.txt
```

## 4. Build

### 4.1. CPU-only build (V0, mặc định)

Từ thư mục gốc của project:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --config Release -j
ctest --test-dir build --output-on-failure
```

`STITCH_ENABLE_CUDA` mặc định là `OFF`. Cấu hình này không cần CUDA Toolkit, không link CUDA runtime và giữ V0 chạy độc lập.

### 4.2. CUDA-enabled build (nền tảng V1)

Yêu cầu NVIDIA CUDA Toolkit (`nvcc`), NVIDIA driver tương thích và CMake 3.18 trở lên. Colab Tesla T4 dùng Compute Capability 7.5 (`sm_75`).

```bash
cmake -S . -B build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=ON \
  -DSTITCH_ENABLE_CUDA=ON \
  -DSTITCH_CUDA_ARCHITECTURES=75
cmake --build build-cuda --parallel
ctest --test-dir build-cuda --output-on-failure
```

Có thể dùng script `scripts/build_cuda_colab.sh` trên Google Colab T4 để thực hiện các bước trên.

**Lưu ý trạng thái:** Phase 0 mới cung cấp CUDA Foundation (runtime/device detection, error handling, memory/image wrappers, stream/event và timing utilities). `--version 1` hiện chỉ kiểm tra nền tảng CUDA và báo `NOT_IMPLEMENTED_PHASE_0`; chưa tạo panorama và không fallback sang CPU V0. Các kernel và pipeline V1 sẽ được thêm ở những giai đoạn tiếp theo.

Executable được tạo tại `build/panorama_stitcher` hoặc `build-cuda/panorama_stitcher` trên Linux. Trên Windows, executable thường nằm trong thư mục cấu hình tương ứng.

## 5. Chạy ghép ảnh

```bash
./build/panorama_stitcher left.jpg right.jpg panorama.jpg --version 0
```

Trong Phase 0, có thể kiểm tra dispatcher và trạng thái CUDA bằng:

```bash
./build-cuda/panorama_stitcher left.jpg right.jpg panorama.jpg --version 1
```

Lệnh kiểm tra này cố ý trả mã thoát `2` vì V1 chưa có các kernel xử lý panorama ở Phase 0. Nó in rõ CUDA backend đã được build hay chưa, runtime có nhìn thấy GPU hay không và thông tin thiết bị nếu có.

Một số tùy chọn:

```text
--runs N                     Số lượt chạy có tính thời gian (mặc định 5)
--working-dimension PX       Chiều dài cạnh lớn nhất khi xử lý (mặc định 1920)
--validation-offset N        Thay đổi vị trí spatial hold-out (0–15)
--reference-image left|right Chọn ảnh tham chiếu (mặc định left)
--strict-quality             Trả mã thoát khác 0 nếu Quality Gate WARNING hoặc FAIL
```

Xem đầy đủ cú pháp:

```bash
./build/panorama_stitcher --help
```

## 6. Chuẩn bị dữ liệu benchmark

Cấu trúc dataset sau khi chuẩn hóa:

```text
dataset/
├── pair_01/
│   ├── small/left.jpg, right.jpg
│   ├── medium/left.jpg, right.jpg
│   └── large/left.jpg, right.jpg
├── pair_02/
├── pair_03/
└── challenging_pair/
```

Thư mục dữ liệu nguồn cần có bốn thư mục cặp ảnh. Mỗi thư mục chứa đúng một ảnh trái và một ảnh phải:

```text
raw_dataset/
├── pair_01/left.jpg, right.jpg
├── pair_02/left.jpg, right.jpg
├── pair_03/left.jpg, right.jpg
└── challenging_pair/left.jpg, right.jpg
```

Chuẩn hóa dữ liệu sang ba mức 1280×720, 1920×1080 và 3840×2160:

```bash
python scripts/prepare_dataset.py \
  --input-dataset /path/to/raw_dataset \
  --output-dir /path/to/prepared_dataset
```

## 7. Benchmark

```bash
python scripts/benchmark_dataset.py \
  --dataset /path/to/prepared_dataset \
  --executable /path/to/panorama_stitcher \
  --results-dir /path/to/results \
  --runs 3
```

Benchmark mặc định chạy 4 cặp ảnh ở ba mức độ phân giải (12 trường hợp). Kết quả gồm panorama, log riêng cho từng trường hợp và `benchmark_summary.csv`. Mỗi lần chạy script sẽ tạo mới/ghi đè file `benchmark_summary.csv` trong `--results-dir`; dữ liệu đầu vào và source code không bị thay đổi.

Có thể dùng một working dimension cố định cho tất cả mức phân giải:

```bash
python scripts/benchmark_dataset.py \
  --dataset /path/to/prepared_dataset \
  --executable /path/to/panorama_stitcher \
  --results-dir /path/to/results_fixed \
  --runs 3 --scale-policy fixed --fixed-working-dimension 1920
```

## 8. Tuning working dimension

```bash
python scripts/tune_working_dimension.py \
  --dataset /path/to/prepared_dataset \
  --executable /path/to/panorama_stitcher \
  --results-dir /path/to/tuning \
  --candidates 1280 1600 1920 --runs 3
```

Công cụ chỉ so sánh working dimension ở runtime; các hằng số thuật toán trong `include/stitch/config.hpp` vẫn là cấu hình biên dịch.

## 9. Kiểm thử tổng hợp Homography

Dùng một ảnh phong cảnh có đủ chi tiết (tối thiểu 900×600 px) để tạo hai ảnh có vùng chồng lấp và ma trận Homography chuẩn:

```bash
python scripts/create_synthetic_pair.py \
  --source-image /path/to/landscape.jpg \
  --output-dir results/synthetic_pair \
  --overlap 0.55
```

Chạy pipeline và đo sai số phép chiếu trên các điểm độc lập so với ma trận chuẩn:

```bash
python scripts/validate_synthetic_homography.py \
  --executable build/panorama_stitcher \
  --synthetic-dir results/synthetic_pair \
  --results-dir results/synthetic_validation \
  --runs 1
```

## 10. Cấu trúc thư mục

- `include/stitch/`: kiểu dữ liệu, cấu hình và API công khai; `cuda_backend.hpp` là giao diện dispatcher không phụ thuộc CUDA header.
- `src/`: implementation C++ của pipeline CPU V0.
- `cuda_common/`: CUDA error handling, memory/image wrappers, stream/event, timing và runtime query dùng chung.
- `cuda_v1/`: CUDA V1 types và điểm khởi tạo pipeline V1; các stage kernels sẽ được bổ sung tại đây.
- `scripts/`: chuẩn bị dataset, benchmark, tuning, kiểm tra dữ liệu và build CUDA Colab.
- `tests/`: regression tests C++ và Python.
- `REFERENCES.md`: tài liệu tham khảo cho các thuật toán được sử dụng.

## 11. Phạm vi phiên bản

- **V0:** CPU tuần tự Homography-only, là reference implementation. Phần thuật toán V0 không phụ thuộc CUDA.
- **V1 Phase 0:** CUDA Foundation và version dispatcher đã được thêm trong backend riêng. Chưa có kernel xử lý sáu stage và chưa tạo panorama.
- **V1 các giai đoạn tiếp theo:** sẽ bổ sung kernel theo từng stage; không thay đổi thuật toán và tham số V0.

Mọi benchmark V0 phải build với `STITCH_ENABLE_CUDA=OFF` hoặc dùng executable CPU-only để giữ baseline độc lập.


## Ablation controls for V0 report

The official V0 run enables exposure compensation, dynamic-programming seam finding, and multi-band blending by default. The following optional command-line flags disable one stage at a time for output-image comparison only:

- `--disable-exposure-compensation`
- `--disable-seam-finding` (uses a row-wise midpoint overwrite seam)
- `--disable-multiband-blending` (uses direct feather blending around the selected seam)

Do not use ablation runs as the official V0 timing baseline. The regular benchmark script invokes the executable without these flags, so all three stages remain enabled.
