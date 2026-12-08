# Báo cáo Day 22 · Nhánh AV · Trương Đặng Minh Khuê · 2A202603785

Môi trường: Python 3.12.7, numpy 2.5.5, máy AMD64 Family 25 Model 80 (CPU). Lệnh đã chạy: `python run_all.py all`, `python run_all.py select`, `python run_all.py reliability`.

## 1. Giai đoạn gây nhiều lỗi nhất

Bảng FN theo giai đoạn và FP theo loại, seed 0–4 (từ `results.json["failures"]`):

| Mức | FN ground | FN cluster | FN size_filter | FN box_or_merge | FP near_object | FP clutter |
|---|---|---|---|---|---|---|
| easy | 0 | 2 | 0 | 40 | 105 | 2706 |
| hard | 0 | 4 | 20 | 126 | 211 | 4348 |

Nhận xét (vì sao precision thấp dù recall cao):
- **Giai đoạn gây FN nhiều nhất** là `box_or_merge` (40/42 FN ở `easy` và 126/150 FN ở `hard`): hai vật thể gần nhau bị gom thành một cụm hoặc tâm hộp L-shape bị lệch quá ngưỡng `max_dist = 2.0 m` (ví dụ khi vật bị che khuất một phần). Ở mức `hard`, `size_filter` cũng tăng lên 20 FN do điểm thưa/che khuất làm cụm bị thu nhỏ dưới ngưỡng kích thước.
- **Precision rất thấp** (khoảng 0.070 ở `easy`, 0.073 ở `hard`) dù recall cao (0.833 ở `easy`) vì **FP `clutter` áp đảo** (2706 FP ở `easy`, 4348 FP ở `hard`): pipeline LiDAR cổ điển không có bộ phân loại ngữ nghĩa nên mọi cụm điểm tĩnh không phải mặt đường (cột đèn, tường, cây cối, rào chắn) lọt qua bộ lọc kích thước đều trở thành hộp dự đoán dương tính giả. Ngoài ra, FP `near_object` (105 ở `easy`, 211 ở `hard`) xảy ra khi một xe lớn bị tách thành nhiều cụm nhỏ.

## 2. Ngưỡng mặt đường và khoảng cách gom cụm

Dẫn các dòng tiêu biểu từ `results.json["sweep"]["mean_over_seeds"]` (trung bình trên seed 0–4):

| Mức | Thuật toán | cluster_dist (m) | ground_dist (m) | P | R | mean IoU | ms/frame |
|---|---|---|---|---|---|---|---|
| easy | grid | 0.2 | 0.15 | 0.046 | 0.875 | 0.413 | 33.87 |
| easy | grid | 0.3 | 0.15 | 0.069 | 0.830 | 0.628 | 27.30 |
| easy | grid | 0.5 | 0.15 | 0.085 | 0.760 | 0.825 | 25.70 |
| easy | grid | 0.3 | 0.08 | 0.069 | 0.830 | 0.628 | 29.34 |
| easy | grid | 0.3 | 0.30 | 0.070 | 0.835 | 0.626 | 28.58 |
| hard | dbscan | 0.3 | 0.15 | 0.057 | 0.789 | 0.314 | 69.54 |
| hard | dbscan | 0.8 | 0.15 | 0.077 | 0.583 | 0.679 | 100.72 |

Tham số nào quan trọng hơn, và khoảng cách gom cụm nhỏ / lớn gây lỗi gì:
- **Khoảng cách gom cụm (`cluster_dist`) ảnh hưởng mạnh hơn nhiều** so với ngưỡng mặt đường (`ground_dist`) trên dữ liệu phẳng này: khi giữ `ground_dist = 0.15 m` và đổi `grid` từ 0.2 m lên 0.5 m (`easy`), `mean IoU` tăng từ 0.413 lên 0.825 và `P` tăng từ 0.046 lên 0.085, trong khi `R` giảm từ 0.875 xuống 0.760. Ngược lại, đổi `ground_dist` từ 0.08 m lên 0.30 m tại `grid 0.3 m` chỉ làm `R` và `mean IoU` thay đổi dưới 0.005.
- **Khoảng cách gom cụm quá nhỏ** (0.2 m với grid, 0.3 m với DBSCAN) làm một chiếc xe bị **tách thành nhiều cụm nhỏ** (over-segmentation), gây tăng mạnh `FP near_object`, giảm `mean IoU` (0.413 ở `easy`, 0.314–0.332 ở `hard`) và giảm precision.
- **Khoảng cách gom cụm quá lớn** (0.5 m với grid, 0.8 m với DBSCAN) làm các xe đứng gần nhau hoặc xe đứng sát tường/cột bị **gộp chung thành một cụm** (under-segmentation), làm giảm recall đáng kể (đặc biệt ở `hard`, R giảm từ 0.794 xuống 0.572 với grid).

## 3. Grid và DBSCAN

So sánh ở cấu hình khoảng cách gần nhau (`0.3 m` và `0.5 m` với `ground_dist = 0.15 m`, trung bình seed 0–4):

| Thuật toán | Mức | Khoảng cách (m) | P | R | mean IoU | ms/frame |
|---|---|---|---|---|---|---|
| grid | easy | 0.3 | 0.069 | 0.830 | 0.628 | 27.30 |
| dbscan | easy | 0.3 | 0.045 | 0.852 | 0.415 | 54.09 |
| grid | easy | 0.5 | 0.085 | 0.760 | 0.825 | 25.70 |
| dbscan | easy | 0.5 | 0.075 | 0.823 | 0.674 | 66.25 |
| grid | hard | 0.3 | 0.073 | 0.706 | 0.486 | 38.10 |
| dbscan | hard | 0.3 | 0.057 | 0.789 | 0.314 | 69.54 |
| grid | hard | 0.5 | 0.078 | 0.572 | 0.689 | 31.45 |
| dbscan | hard | 0.5 | 0.075 | 0.695 | 0.525 | 82.51 |

Nhận xét:
- **Tốc độ**: `grid` nhanh hơn `dbscan` khoảng **2 đến 2.6 lần** (25.7–38.1 ms/frame so với 54.1–82.5 ms/frame) do gom cụm theo ô lưới BEV bằng union-find có độ phức tạp gần tuyến tính, không phải truy vấn lân cận bán kính từng điểm như DBSCAN.
- **Chất lượng**: Ở cùng bán kính danh định, `grid` (với `reach=1` giãn 8-lân cận, tầm nối thực tế rộng hơn `cell`) cho `mean IoU` và `P` cao hơn, trong khi `dbscan` giữ `R` cao hơn ở mức `0.5 m` (0.823 vs 0.760 ở `easy`; 0.695 vs 0.572 ở `hard`) vì ít gộp nhầm các vật gần nhau.

## 4. L-shape và hộp thẳng trục (AABB)

| Mức | mean IoU L-shape | mean IoU AABB |
|---|---|---|
| easy | 0.630 | 0.608 |
| hard | 0.485 | 0.486 |

Khi nào L-shape không giúp:
- L-shape cải thiện IoU ở `easy` (0.630 vs 0.608) khi cụm điểm phản ánh rõ hai cạnh vuông góc của xe xoay góc.
- L-shape **không giúp** (thậm chí ngang bằng AABB: 0.485 vs 0.486 ở `hard`) khi: (1) xe nằm gần như thẳng trục (yaw ≈ 0 hoặc π/2), (2) cụm điểm chỉ nhìn thấy **một cạnh** hoặc quá thưa/bị che khuất một phần khiến tiêu chí closeness không xác định được góc xoay đúng, hoặc (3) cụm bị gộp/tách mảnh ở cảnh đông đúc (`hard`) làm hình dạng cụm không còn là chữ L.

## 5. Lỗi cảm biến

Recall theo loại lỗi trên dữ liệu tổng hợp (`results.json["faults"]`, mức `easy`, cấu hình mặc định):

| Điều kiện lỗi | Mức độ | Recall | Độ giảm Recall | Precision | mean IoU |
|---|---|---|---|---|---|
| `none` | 0 | 0.833 | 0.000 | 0.070 | 0.630 |
| `noise` | 0.05 m | 0.825 | 0.008 | 0.066 | 0.579 |
| `noise` | 0.10 m | 0.790 | 0.044 | 0.064 | 0.513 |
| `noise` | 0.20 m | 0.639 | 0.194 | 0.056 | 0.361 |
| `dropout` | 0.25 | 0.829 | 0.004 | 0.065 | 0.564 |
| `dropout` | 0.50 | 0.738 | 0.095 | 0.057 | 0.479 |
| `dropout` | 0.75 | 0.425 | 0.409 | 0.062 | 0.295 |
| `sector` | 90° | 0.607 | 0.226 | 0.068 | 0.604 |

Lỗi nào làm recall giảm mạnh nhất, vì sao:
- **`dropout 0.75` (rơi 75% điểm)** làm recall giảm mạnh nhất: từ **0.833 xuống 0.425** (giảm 0.409, gần một nửa), đồng thời `mean IoU` giảm xuống 0.295. Nguyên nhân là khi mất 75% số điểm, mật độ điểm trên các xe ở xa giảm xuống dưới `min_pts = 8` của bước gom cụm nên không tạo thành cụm, hoặc cụm còn lại bị tách mảnh/thu nhỏ và bị bộ lọc kích thước loại bỏ.
- Đứng thứ hai là mất cung `sector 90°` (recall giảm còn 0.607, mất hoàn toàn các xe nằm trong góc phần tư bị che) và `noise 0.2 m` (recall giảm còn 0.639, nhiễu lớn làm điểm phân tán khỏi ô/bán kính gom cụm và làm sai lệch kích thước hộp).

### Q5b (Bonus C · Cờ tin cậy)

- **Ngưỡng chọn trên dev seeds `[0, 1, 2]`** (từ `results.json["reliability"]`):
  - `point_retention`: degraded `< 0.751`, unreliable `< 0.600`
  - `ground_inlier_ratio`: degraded `< 0.281`, unreliable `< 0.230`
  - `fusion_match_rate`: degraded `< 0.558`, unreliable `< 0.558`
  - Với `fusion_match_rate`, hai ngưỡng chọn trên dev trùng nhau nên tín hiệu này không có vùng `DEGRADED`: khung có tỉ lệ khớp camera dưới 0.558 chuyển thẳng sang `UNRELIABLE`.
- **Tỉ lệ gắn cờ trên held-out seeds `[3, 4]`** (`DEGRADED` hoặc `UNRELIABLE`):
  - Dữ liệu sạch (`none`): **0.167** (16.7%, toàn bộ là `UNRELIABLE` ở mức hard/khung ít điểm)
  - `noise 0.05`: 0.167 | `noise 0.1`: 0.250 | `noise 0.2`: **1.000**
  - `dropout 0.25`: 0.500 | `dropout 0.5`: **1.000** | `dropout 0.75`: **1.000**
  - `sector 90°`: 0.583
  - `extrinsic 0.1 m / 2°`: 0.583 | `extrinsic 0.2 m / 5°`: **0.917**
- **Tỉ lệ báo động giả trên dữ liệu sạch (held-out)**: **0.167** trên `easy` và **0.250** trên `hard`. Cờ tin cậy phát hiện rất tốt các lỗi nặng (`noise 0.2`, `dropout 0.5/0.75`, `extrinsic 0.2 m / 5°`), nhưng vẫn có báo động giả ở cảnh khó do biến thiên số điểm tự nhiên và tỉ lệ khớp camera.

## 6. Đề xuất cấu hình và rủi ro còn lại

- Tiêu chí chọn (chỉ dùng seed 0–2): F1 cao nhất trên tập tuning seed `[0, 1, 2]` (tính từ precision và recall trung bình).
- Cấu hình chọn:
  - `easy`: `dbscan`, `cluster_dist = 0.8 m`, `ground_dist = 0.3 m` (dev seed 0–2: F1 = 0.150, R = 0.774)
  - `hard`: `grid`, `cluster_dist = 0.5 m`, `ground_dist = 0.15 m` (dev seed 0–2: F1 = 0.147, R = 0.620)
- Số đo held-out seed 3–4 (P / R / F1 / mean IoU):
  - `easy`: P = 0.094 / R = 0.815 / F1 = 0.168 / mean IoU = 0.820
  - `hard`: P = 0.071 / R = 0.500 / F1 = 0.125 / mean IoU = 0.680
- Một rủi ro còn lại khi đưa lên xe thật:
  - Pipeline tách mặt đường bằng **một mặt phẳng RANSAC duy nhất** giả định đường phẳng trên toàn vùng 30–50 m; khi xe thật đi qua **đường dốc, gờ giảm tốc hoặc ngã tư nghiêng**, mặt phẳng đơn sẽ cắt nhầm phần thấp của xe hoặc để sót mặt đường dốc thành cụm rác. Ngoài ra, bộ phát hiện không phân biệt được vật tĩnh (cột, tường) và xe thật nếu thiếu phân loại ngữ nghĩa hoặc lọc đa cảm biến ổn định.

## 7. Lệch ngoại tham số camera

Tính độ lệch ngang khi yaw lệch 2° ở khoảng cách 30 m:
$\Delta y = 30 \cdot \tan(2^\circ) = 30 \cdot 0.03492 = 1.0476\text{ m} \approx 1.05\text{ m}$.

Đối chiếu hai cấu hình `easy` trong `results/extrinsic.csv`:

- Kết quả tính tay (m): 1.05 m (1.048 m)
- Số đo thực nghiệm: `easy (0.1 m, 2°)` lệch 39.87 px, IoU 2D = 0.439, R = 0.528, P = 0.783; `easy (0.2 m, 5°)` lệch 97.08 px, IoU 2D = 0.165, R = 0.268, P = 0.418.

Vì sao tịnh tiến 0,1–0,2 m ít hại hơn quay 2–5°:
- **Sai số tịnh tiến** (0.1–0.2 m) chỉ dịch chuyển điểm một lượng cố định trong không gian 3D, nên khi chiếu lên ảnh độ lệch pixel tỉ lệ nghịch với khoảng cách ($f \cdot \Delta t / Z$): ở `dt = 0.2 m, yaw = 0°`, lệch pixel trung vị chỉ là **9.68 px** (`13.64 px` ở `< 20 m` và `6.27 px` ở `>= 20 m`), giữ được IoU 2D = 0.829 và recall = 0.772.
- Ngược lại, **sai số góc quay yaw** (2–5°) tạo ra độ lệch trên ảnh gần như không đổi theo khoảng cách ($\Delta u \approx f \cdot \tan(\Delta\theta)$ ≈ 35 px cho 2° và 87.5 px cho 5° với $f \approx 1000\text{ px}$), còn độ lệch trên mặt đất tăng tuyến tính theo khoảng cách (1.05 m ở 30 m với 2°), làm hộp 3D chiếu lên trượt hẳn khỏi hộp 2D của camera và phá vỡ phép khớp `iou_2d >= 0.3`.

## 8. Hợp nhất camera và LiDAR

Từ `results/fusion.csv` (phạm vi trong tầm nhìn camera `fov`):
- Mức `easy`: precision trước/sau **0.087 -> 0.923**, recall trước/sau **0.846 -> 0.780**.
- Mức `hard`: precision trước/sau **0.096 -> 0.917**, recall trước/sau **0.739 -> 0.609**.

Camera ở đây là camera giả lập từ nhãn thật (lạc quan):
- Hộp camera được sinh bằng cách chiếu trực tiếp các nhãn thật (ground truth) trong tầm nhìn rồi cộng nhiễu Gaussian ($\sigma = 4\text{ px}$) và bỏ sót ngẫu nhiên 10%, **hoàn toàn không có hộp dương tính giả (hallucination/FP)** trên nền đường, cột hay biển quảng cáo. Do đó, mọi cụm `clutter` từ LiDAR không khớp với hộp camera đều bị loại sạch, làm precision tăng vọt lên > 0.91. Trên xe thật, camera có thể sinh FP (ví dụ nhận nhầm xe in trên biển quảng cáo như kịch bản *Xe ma*) hoặc bị lóa/mưa, nên mức tăng precision sẽ thấp hơn và có rủi ro giữ nhầm FP nếu cả hai cảm biến không đồng thuận đúng cách.

Độ trễ (`results.json["latency"]`, p50 / p95 ms, grid và DBSCAN):
- `easy grid`: p50 = **32.38 ms**, p95 = **37.87 ms**
- `easy dbscan`: p50 = **62.65 ms**, p95 = **70.37 ms**
- `hard grid`: p50 = **41.67 ms**, p95 = **47.69 ms**
- `hard dbscan`: p50 = **81.40 ms**, p95 = **97.79 ms**

## Bonus (nếu làm)

- **Bonus C (`reliability_flag`)**: Đã cài đặt `reliability_flag` trong `src/av/lidarlab/reliability.py`, chạy `python run_all.py reliability` để tinh chỉnh ngưỡng trên dev seeds `[0, 1, 2]` và đánh giá trên held-out seeds `[3, 4]`, sinh `src/av/results/reliability.csv`. Kết quả chi tiết và tỉ lệ báo động giả trên dữ liệu sạch được trình bày ở mục **Q5b** phía trên.

## Ghi nhận hỗ trợ

- Dùng Antigravity để hỗ trợ cài đặt TODO 1–8 và Bonus C, tổng hợp số liệu báo cáo.
- Dùng Claude Code để rà soát code theo docstring, chạy kiểm thử và viết các script `src/av/viz/` để trực quan hoá từng TODO.
- Tôi đã đọc lại, chạy thử và giải thích được từng bước; số liệu lấy từ `results.json` / `results/*.csv` và đã kiểm bằng `verify.py --rerun`.
