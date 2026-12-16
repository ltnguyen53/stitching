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

**Lưu ý trạng thái:** CUDA V1 hiện có CUDA Foundation và các API/kernel stage-level cho Stage 1 Preprocessing, Stage 2 Harris, Stage 3 Description, Stage 4 Matching và Stage 5 Homography. Stage 6 Warp/Blend và tích hợp full pipeline chưa hoàn thành. Lựa chọn V1 không fallback sang CPU V0.

Executable được tạo tại `build/panorama_stitcher` hoặc `build-cuda/panorama_stitcher` trên Linux. Trên Windows, executable thường nằm trong thư mục cấu hình tương ứng.

## 5. Chạy ghép ảnh

```bash
./build/panorama_stitcher left.jpg right.jpg panorama.jpg --version 0
```

Trong giai đoạn V1 chưa đủ sáu stage, có thể kiểm tra dispatcher và trạng thái CUDA bằng:

```bash
./build-cuda/panorama_stitcher left.jpg right.jpg panorama.jpg --version 1
```

Lệnh kiểm tra này cố ý trả mã thoát `2` vì V1 chưa có full pipeline panorama. Sau V1.5, source đã có 13/24 kernel thuộc năm stage đầu; lệnh vẫn chỉ báo trạng thái backend/runtime/device và không tuyên bố đã tạo panorama GPU.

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
- `cuda_v1/`: CUDA V1 types, điểm khởi tạo backend và các stage kernels. `Stage1V1.cu` đến `Stage5V1.cu` triển khai Preprocessing, Harris Detection, Description, Matching và Homography; `Stage5HomographyPolicy.cpp` giữ sample scheduling và refit policy CPU có thể kiểm thử độc lập.
- `scripts/`: chuẩn bị dataset, benchmark, tuning, kiểm tra dữ liệu và build CUDA Colab.
- `tests/`: regression tests C++ và Python.
- `REFERENCES.md`: tài liệu tham khảo cho các thuật toán được sử dụng.

## 11. Phạm vi phiên bản

- **V0:** CPU tuần tự Homography-only, là reference implementation. Phần thuật toán V0 không phụ thuộc CUDA.
- **V1 Phase 0:** CUDA Foundation và version dispatcher đã được thêm trong backend riêng.
- **V1.1 – Preprocessing:** đã implement ba kernel `rgbToGrayKernel`, `convHorizontalKernel` và `convVerticalKernel` trong `cuda_v1/src/Stage1V1.cu`. Input là ảnh RGB đã resize về working dimension; resize vẫn ở CPU. Kết quả grayscale được giữ trên device memory.
- **V1.2 – Multi-scale Harris:** đã implement năm kernel mới trong `cuda_v1/src/Stage2V1.cu`: resampling sqrt(2), Sobel products, Harris response, block maximum reduction, NMS và subpixel refinement. Tổng cộng tại mốc V1.2 là 8/24 kernel thuộc 2/6 stage.
- **V1.3 – Description:** đã implement `describeKeypointsKernel` và `gatherValidKernel` trong `cuda_v1/src/Stage3V1.cu`. Descriptor 128D tiếp tục nằm trên GPU; CPU chỉ nhận validity flags và keypoint metadata nhỏ.
- **V1.4 – Matching:** đã implement `pairwiseDistanceKernel` và `nearestTwoKernel` trong `cuda_v1/src/Stage4V1.cu`; CPU giữ ratio, mutual, stable ordering và physical-keypoint duplicate policy.
- **V1.5 – Homography:** đã implement `ransacFitScoreKernel` trong `cuda_v1/src/Stage5V1.cu`. Một thread xử lý một hypothesis gồm normalized DLT, Jacobi 9×9, inverse và symmetric transfer error. CPU giữ deterministic sample generation, spatial support, best-model selection, adaptive stopping và hai lần refit. Input phải là training matches, không có hold-out matches.
- **V1 tổng thể:** chưa hoàn thành; chưa có full CUDA panorama cho đến khi Stage 6 được triển khai và sáu stage được tích hợp. Không được dùng timing stage-level làm full-pipeline benchmark.

Mọi benchmark V0 phải build với `STITCH_ENABLE_CUDA=OFF` hoặc dùng executable CPU-only để giữ baseline độc lập.


## Ablation controls for V0 report

The official V0 run enables exposure compensation, dynamic-programming seam finding, and multi-band blending by default. The following optional command-line flags disable one stage at a time for output-image comparison only:

- `--disable-exposure-compensation`
- `--disable-seam-finding` (uses a row-wise midpoint overwrite seam)
- `--disable-multiband-blending` (uses direct feather blending around the selected seam)

Do not use ablation runs as the official V0 timing baseline. The regular benchmark script invokes the executable without these flags, so all three stages remain enabled.


## 12. CUDA V1.1 – Preprocessing

Stage 1 trong V1.1 gồm đúng ba kernel cơ bản, mỗi CUDA thread xử lý một pixel đầu ra:

1. `rgbToGrayKernel`: đọc RGB interleaved và tính luminance `((0.299f * R) + (0.587f * G) + (0.114f * B)) / 255.0f`.
2. `convHorizontalKernel`: convolution Gaussian 1-D theo X, ghi intermediate float image.
3. `convVerticalKernel`: convolution Gaussian 1-D theo Y, ghi grayscale output cuối cùng.

Các quy tắc giữ từ `src/preprocess.cpp`:

- Sigma lấy từ `makeRuntimeScaleConfig(width, height).preprocess_sigma_px`.
- Radius bằng `clamp(ceil(3 * sigma), 1, 5)`.
- Gaussian weights được tính ở host bằng `double`, chuẩn hóa bằng tổng `double`, sau đó lưu dưới dạng `float`.
- Hai convolution dùng float accumulator và replicate-border (`clamp` tọa độ về pixel biên gần nhất).
- Không có resize kernel trong V1.1; `resizeToWorkingDimension()` tiếp tục chạy trên CPU theo thiết kế đã thống nhất.
- Grayscale output được giữ trên GPU để các stage sau có thể đọc trực tiếp. RGB input, weights và horizontal temporary buffer chỉ tồn tại trong thời gian Stage 1.

CUDA thread mapping dùng block 2-D `16 x 16`; grid phủ toàn bộ ảnh và các thread thừa ở mép ảnh return trước khi truy cập memory. Mỗi launch được kiểm tra bằng `cudaGetLastError()`. CUDA Events đo H2D transfer và từng kernel; stream được synchronize trước khi giải phóng temporary buffers để bảo đảm lifetime an toàn.

### Build trên Colab T4

```bash
cmake -S . -B build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=ON \
  -DSTITCH_ENABLE_CUDA=ON \
  -DSTITCH_CUDA_ARCHITECTURES=75
cmake --build build-cuda --parallel
ctest --test-dir build-cuda --output-on-failure
```

Để tạo build đối chiếu floating-point với V0, có thể bật `-DSTITCH_CUDA_DISABLE_FMAD=ON` (tương đương thêm `--fmad=false` cho CUDA compilation). Đây là build xác minh số học; không mặc định bật trong benchmark hiệu năng.

### Trạng thái sau V1.1 (mốc lịch sử)

- Đã implement: 3/24 kernel, thuộc Stage 1/6.
- Chưa tích hợp full V1, chưa có panorama output từ V1.
- CPU-only V0 vẫn build độc lập và là reference.
- Môi trường phát triển không có `nvcc`/GPU thì chỉ kiểm tra được CPU build; cần build và chạy CUDA thực tế trên Colab Tesla T4 trước khi xác nhận kernel runtime và numerical parity.

## 13. CUDA V1.2 – Multi-scale Harris Detection

Stage 2 có năm kernel mới. Scale-space tiếp tục tái sử dụng hai Gaussian convolution kernel của Stage 1, vì V0 cũng blur ngang/dọc bằng Gaussian 5 tap trước khi bilinear resampling.

| Kernel | CUDA mapping | Công việc |
|---|---|---|
| `resampleSqrt2Kernel` | Một thread/output pixel | Bilinear sampling theo tọa độ center-aligned và scale step √2 |
| `sobelProductsKernel` | Một thread/pixel | Sobel 3×3, ghi `Ix²`, `Iy²`, `IxIy` |
| `harrisResponseKernel` | Một thread/pixel | Tổng cửa sổ 5×5 bằng double accumulator và Harris formula |
| `blockMaxKernel` | Một block/response tile | Shared-memory reduction, thread 0 atomic max vào scalar |
| `nmsSubpixelKernel` | Một thread/pixel | Relative threshold, NMS 9×9, tie-break row-major, subpixel refinement |

V0 dùng integral image double để tính box sum 5×5. V1.2 cộng trực tiếp 25 mẫu với double accumulator trong mỗi thread. Công thức và precision accumulator không đổi, nhưng summation order khác; do đó cần so sánh bằng tolerance, không giả định bit-identical.

Sau NMS, GPU ghi candidate record cố định theo từng pixel (normalized response, subpixel offset, valid flag). CPU giữ nguyên việc sort candidate theo response/y/x trong từng cell 10×8, round-robin quota, per-cell cap, global sorting và cross-scale duplicate removal. Không thêm device-side compaction/top-K trong Basic CUDA.

`runStage2HarrisDetectionV1()` nhận grayscale image đã có trên GPU, xây dựng scale-space trên device và trả `stitch::Keypoint` cùng timing riêng cho GPU và CPU candidate selection. API này hiện là stage-level implementation; CLI chưa chạy full pipeline.

Để kiểm chứng trên Colab T4, so sánh từng scale image, gradient products, Harris response, global max, candidate count/coordinates/offsets và danh sách keypoint cuối. Có thể tạo build numerical-check với `-DSTITCH_CUDA_DISABLE_FMAD=ON`; benchmark hiệu năng không mặc định bật cờ này.

**Trạng thái V1.2:** 8/24 kernel, 2/6 stage đã có source implementation. Môi trường tạo package không có `nvcc`/GPU nên CUDA compilation, runtime, sanitizer và numerical parity thực tế vẫn phải xác nhận trên Colab T4.


## 14. CUDA V1.3 – Description

Stage 3 bổ sung đúng hai kernel trong kiến trúc 24 kernel:

| Kernel | CUDA mapping | Công việc |
|---|---|---|
| `describeKeypointsKernel` | Một thread/keypoint | Orientation histogram 36 bins, sáu smoothing passes, dominant orientation, descriptor 4×4×8 và RootSIFT |
| `gatherValidKernel` | Một thread/descriptor hợp lệ | Stable compaction, giữ thứ tự keypoint đầu vào và mapping keypoint từ working coordinates sang native coordinates |

### Hành vi V0 được giữ lại

- Descriptor gradient sử dụng central difference tại tọa độ subpixel; mỗi mẫu gradient lấy bằng bilinear interpolation. Không sử dụng Sobel 3×3 của Harris detector.
- Dominant orientation lấy mẫu vùng hỗ trợ bán kính `8 × scale`, Gaussian sigma `5 × scale`, histogram 36 bins và nội suy tuyến tính giữa hai bin góc kề nhau.
- Orientation histogram được làm mượt đúng sáu lượt bằng bộ lọc vòng `[0.25, 0.50, 0.25]`.
- Với cấu hình hiện tại, chỉ một dominant orientation được giữ cho mỗi keypoint; multi-orientation assignment và affine shape adaptation đều đang disabled trong `config.hpp`.
- Descriptor lấy mẫu theo lưới 16×16; histogram 4×4 spatial cells × 8 orientation bins tạo 128 phần tử. Nội suy không gian và góc được thực hiện theo đúng vòng lặp của V0.
- RootSIFT thực hiện L1 normalization, square root từng phần tử rồi L2 normalization; các tổng norm dùng double accumulator và descriptor suy biến bị loại.
- Sau khi mô tả, keypoint x/y được map sang native pixel-center coordinates; scale được nhân với geometric scale support như `mapFeaturesToNativeResolution()` trong V0.

### Stable valid-descriptor compaction

Kernel `describeKeypointsKernel` ghi một descriptor record cố định cho mỗi keypoint cùng một validity flag. CPU tải về duy nhất một integer flag/keypoint và quét theo thứ tự tăng dần để tạo `valid_indices`. Kernel `gatherValidKernel` dùng danh sách này để compact descriptor trên GPU. Cách làm giữ đúng thứ tự mà vector `features` của V0 được tạo ra; không dùng atomic compaction vì thứ tự ghi atomic không xác định. Descriptor 128D không được copy về CPU. Chỉ keypoint metadata sau compaction được tải về để phục vụ host bookkeeping ở các stage sau.

### Giới hạn và kiểm chứng

V1.3 triển khai đúng hai cờ cấu hình đang hoạt động trong V0: `use_multi_orientation_assignment=false` và `use_affine_shape_adaptation=false`. Host wrapper chủ động từ chối cấu hình khác thay vì âm thầm chạy một thuật toán thiếu tính năng. Một CUDA thread tuần tự tính toàn bộ histogram/descriptor của một keypoint để giữ code Basic CUDA dễ kiểm tra; đây có thể là bottleneck do local arrays và công việc tuần tự, cần profiling trước khi chọn tối ưu V2/V3.

Trên Colab Tesla T4 cần đối chiếu: số descriptor hợp lệ, keypoint ID/order, dominant orientation, từng giá trị descriptor 128D, RootSIFT norm, keypoint native coordinates và scale. Dùng build numerical-check với `-DSTITCH_CUDA_DISABLE_FMAD=ON` để giảm một nguồn sai khác floating-point. Môi trường tạo package không có `nvcc`/GPU nên CUDA compilation, runtime, Compute Sanitizer và numerical parity thực tế chưa được xác nhận ở đây.

**Trạng thái tại mốc V1.3 (lịch sử):** 10/24 kernel, 3/6 stage có source implementation. Trạng thái mới nhất sau V1.5 được ghi ở phần CUDA V1 progress bên dưới.

## CUDA V1 progress

The current source contains 13 of the planned 24 Basic CUDA kernels across Stages 1–5. Stage 6 (Warping and Blending) and full-pipeline integration remain incomplete. Stage 4 ratio/mutual policy and Stage 5 RANSAC sampling, best-model control, adaptive stopping and final refits remain CPU-side by design.

### V1.4 Matching details

Stage 4 is implemented with `pairwiseDistanceKernel` and `nearestTwoKernel`. The latter is launched in both directions. CPU post-processing retains the exact ratio/mutual/sorting/physical-identity policy. The V1 pairwise kernel computes the full matrix (about 61 MiB at 4000×4000 features), whereas V0 uses dynamic early abandonment; the nearest-two outputs are designed to remain equivalent, but early-abandon counters are not comparable. CUDA compilation/runtime verification remains pending until a Colab Tesla T4 environment is used.

### V1.5 – Homography Estimation

Stage 5 adds the CUDA kernel `ransacFitScoreKernel`: one thread performs one
complete RANSAC hypothesis, including Hartley-normalized DLT, the Jacobi 9x9
smallest-eigenvector solve, homography denormalization/inversion, and symmetric
transfer-error scoring. A packed inlier bitset accompanies each hypothesis so
the host can recover the winning consensus without repeating the full scoring
operation.

CPU code retains deterministic sample generation (`std::mt19937`, seed
20261103), PROSAC-like pool growth, both-image spatial support checks, ordered
best-model selection, adaptive stopping, and the two final normalized-DLT
refits. The input to Stage 5 must be the training-match set only; the spatial
hold-out set must remain excluded from fitting.

The current Basic CUDA launch computes up to 3000 hypotheses in one wide batch.
The CPU applies the V0 adaptive stopping limit while consuming results in
iteration order, but GPU calculations beyond that selected prefix may already
have run. This limitation is explicit and should be profiled before designing
a later streamed/batched optimization. CUDA execution and numerical parity
remain unverified until a Colab Tesla T4 run.
