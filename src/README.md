# Panorama Stitching — CPU V0 and Basic CUDA V1

## 1. Giới thiệu

Project có hai backend chính thức: **V0 CPU Sequential** làm reference và **V1 Basic CUDA** chạy các phép tính chính của sáu stage panorama trên GPU. Cả hai sử dụng một ma trận Homography toàn cục (Homography-only). V0 được giữ làm baseline CPU; V1 dùng kernel CUDA cơ bản và hai CUDA streams độc lập cho nhánh ảnh A/B trước khi đồng bộ tại Matching.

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

- CPU V0: CMake 3.16 trở lên, trình biên dịch C++17 và thư viện JPEG.
- CUDA V1: CMake 3.18 trở lên, NVIDIA CUDA Toolkit/compiler (`nvcc`) và GPU NVIDIA.
- Mục tiêu chạy đầu tiên: Google Colab NVIDIA T4 (`sm_75`).
- Python 3 (benchmark và các script dữ liệu).
- Các gói Python: `numpy`, `Pillow`, `pandas`, `matplotlib`.

Cài các gói Python:

```bash
python -m pip install -r requirements.txt
```

## 4. Build

Từ thư mục gốc của project:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --config Release -j
ctest --test-dir build --output-on-failure
```

Executable được tạo tại `build/panorama_stitcher` trên Linux. Trên Windows, executable thường nằm trong `build/Release/panorama_stitcher.exe`.

### Build CUDA V1 trên Google Colab T4

Chọn `Runtime → Change runtime type → T4 GPU`, sau đó chạy:

```bash
bash scripts/build_cuda_colab.sh
```

Script build với `STITCH_ENABLE_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=75`, chạy CPU regression tests. CUDA device information được truy vấn trực tiếp khi chạy panorama V1.

Để chạy V1 với ảnh thật:

```bash
./build_cuda_t4/panorama_stitcher left.jpg right.jpg panorama_v1.jpg --version 1 --runs 5
```

CPU V0 vẫn chạy với `--version 0`. Nếu build CPU-only, `--version 1` sẽ báo `CUDA_BACKEND_STATUS: NOT_BUILT`.

## 5. Chạy ghép ảnh

```bash
./build/panorama_stitcher left.jpg right.jpg panorama.jpg --version 0
```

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
  --version 0 --runs 5
```

Benchmark mặc định chạy 4 cặp ảnh ở ba mức độ phân giải (12 trường hợp). Chọn backend bằng `--version 0` (CPU V0) hoặc `--version 1` (CUDA V1). Kết quả gồm panorama, log riêng cho từng trường hợp và `benchmark_summary.csv`. Mỗi lần chạy script sẽ tạo mới/ghi đè file `benchmark_summary.csv` trong `--results-dir`; dữ liệu đầu vào và source code không bị thay đổi.
Để đo V1, build CUDA trên Colab T4 trước rồi đổi `--version 0` thành `--version 1`. Cùng một script và CSV schema được dùng cho hai backend; notebook lấy các cột macro-stage để vẽ biểu đồ và tính speedup. Không có command benchmark stage riêng.

Có thể dùng một working dimension cố định cho tất cả mức phân giải:

```bash
python scripts/benchmark_dataset.py \
  --dataset /path/to/prepared_dataset \
  --executable /path/to/panorama_stitcher \
  --results-dir /path/to/results_fixed \
  --runs 5 --scale-policy fixed --fixed-working-dimension 1920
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

- `include/stitch/`: kiểu dữ liệu, cấu hình và API công khai.
- `src/`: implementation C++ của pipeline.
- `scripts/`: chuẩn bị dataset, benchmark, tuning và kiểm tra dữ liệu tổng hợp.
- `tests/`: regression tests C++ và Python.
- `REFERENCES.md`: tài liệu tham khảo cho các thuật toán được sử dụng.
- `cuda_common/src/cuda_pipeline.cu`: host orchestration (memory, stream, timing, gọi các stage); không chứa kernel body.
- `cuda_v1/src/Stage1V1.cu` ... `Stage5V1.cu` và ba file con `Stage6V1_Warp.cu`, `Stage6V1_Seam.cu`, `Stage6V1_Blend.cu`: kernel bodies được tách theo stage; Stage 6 tách tiếp theo nhóm Warp/Exposure, Seam và Blending/Crop.
- `cuda_v1/include/stitch_cuda/v1/cuda_v1_types.cuh`: POD structures dùng chung giữa host và device.
- `cuda_v1/include/stitch_cuda/v1/cuda_v1_device_helpers.cuh`: helper device dùng chung.
- `cuda_v1/include/stitch_cuda/v1/stage_kernels.cuh`: host launch-wrapper declarations cho từng kernel.

## 11. CUDA V1 Basic CUDA — Google Colab NVIDIA T4

`STITCH_ENABLE_CUDA=OFF` là mặc định để CPU V0 luôn build được mà không cần CUDA Toolkit. Khi bật CUDA, source build thêm `stitch_cuda_common` và tích hợp backend V1 vào cùng executable. T4 dùng compute capability 7.5, nên script Colab build với `CMAKE_CUDA_ARCHITECTURES=75`.

### Kiến trúc streams

- Stream A: upload ảnh A, resampling, preprocessing, multi-scale Harris/NMS và descriptor.
- Stream B: thực hiện các thao tác tương tự độc lập cho ảnh B.
- Hai stream được đồng bộ trước Matching. Matching, Homography và Warp/Blend chạy trong stream điều phối vì cần dữ liệu từ cả hai ảnh.

Các staging buffer quan trọng dùng page-locked host memory; tài nguyên cho hai nhánh được cấp phát trước khi enqueue kernel để tránh cấp phát đồng bộ xen giữa các nhánh.

### Phạm vi xử lý

Các phép tính chính trên GPU gồm resize, grayscale/Gaussian, gradient/Harris response/NMS, orientation/descriptor/RootSIFT, pairwise L2/top-2/ratio/mutual matching, normalized DLT/RANSAC hypothesis scoring, inverse warp, exposure sampling/application, DP seam, multi-band pyramid/blending và crop. Một số bước điều phối nhỏ vẫn ở host: candidate quota/ordering, spatial validation split, seeded RANSAC sample scheduling và best-model control, median selection của exposure, canvas geometry và Quality Gate. Các bước này không thay thế phép tính ảnh chính của từng stage.

### Chạy V1 panorama

```bash
./build_cuda_t4/panorama_stitcher left.jpg right.jpg panorama_v1.jpg --version 1 --runs 5
```

`--version 1` chạy trực tiếp pipeline panorama CUDA và cần hai ảnh đầu vào. GPU được truy vấn ngay khi pipeline V1 thật bắt đầu chạy; không có executable kiểm tra CUDA tách rời.

### Đo thời gian

V1 xuất macro-stage timing, end-to-end, thời gian upload ảnh đầu vào, download panorama cuối và tổng device stage-span được đo. Các bản sao metadata trung gian được tính trong stage chứa chúng; do đó hai trường H2D/D2H trên chỉ là thời gian transfer ảnh đầu vào và panorama đầu ra, không phải tổng mọi transfer nội bộ. Stage timings A/B được đo theo critical-path span của nhánh chậm hơn; tổng device stage-span không phải tổng thời gian kernel busy của GPU. Notebook có thể dùng cùng `scripts/benchmark_dataset.py` với `--version 0` và `--version 1` để tạo bảng so sánh.

### Trạng thái xác minh

CPU V0 đã build và 11/11 regression tests PASS sau khi tách stage kernels; CPU implementation không bị thay đổi. Source CUDA được chia theo Stage 1–5 và ba nhóm con của Stage 6; mỗi kernel, device helper và launch wrapper đều có comment giải thích mục đích, input/output và mapping thread/block. Log Colab trước đó đã thất bại compile do các macro CUDART_INF/NAN không được khai báo; bản cập nhật thay chúng bằng các helper IEEE-754 device-safe. Môi trường phát triển hiện tại không có `nvcc` hoặc GPU nên bản cập nhật này chưa được xác nhận compile trên T4. Chạy script trên Colab T4 trước khi báo cáo timing hoặc parity; không sử dụng số timing CUDA chưa đo thực tế.
