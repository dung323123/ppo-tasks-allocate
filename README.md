# Reinforcement Learning for Multi-Robot Task Allocation (MRTA)

Dự án RL ứng dụng cho bài toán phân công nhiệm vụ đa robot trong kho vận, không mô phỏng Gazebo.

## Chức năng của hệ thống
Hệ thống này mô phỏng tầng ra quyết định cấp cao cho đội robot trong kho: tại mỗi thời điểm, chọn robot nào nhận job nào để tối ưu vận hành toàn cục.  
Mục tiêu thực tế:
- tăng năng suất hoàn thành job (throughput),
- giảm trễ deadline (tardiness),
- giảm lãng phí tài nguyên (robot idle, di chuyển không cần thiết),
- tạo chính sách phân công có thể tái dùng cho các bài toán fleet orchestration/WES.

Nói ngắn gọn, đây là một framework để đánh giá và huấn luyện policy phân công task đa robot trước khi tích hợp vào hệ thống vận hành thật.

## Giới thiệu nhanh về PPO và chiến lược so sánh
`PPO (Proximal Policy Optimization)` là thuật toán policy-gradient tối ưu trực tiếp policy `pi(a|s)` (xác suất chọn action khi biết state).  
Điểm mạnh của PPO là dùng cơ chế **clipped objective** để giới hạn mức thay đổi policy mỗi lần cập nhật, nhờ đó train ổn định hơn REINFORCE/policy gradient cơ bản.

Trong dự án này:
- Input của policy: vector trạng thái hệ thống (robot state + top-K job + global signals).
- Output của policy: phân phối xác suất trên action rời rạc `N*K + 1` (gán robot-job hoặc NO-OP).
- Mục tiêu tối ưu: tổng reward kỳ vọng, trong đó reward phản ánh trực tiếp KPI vận hành (done, lateness, distance, congestion).

Lý do chọn PPO cho bài toán MRTA:
- ổn định khi môi trường stochastic,
- xử lý action space rời rạc tương đối lớn,
- đuọc hiện thực sẵn trong `Stable-Baselines3`.

Để đánh giá, PPO được so sánh với các heuristic chuẩn:
- `NA (Nearest-Available)`: robot rảnh gần pickup nhất.
- `EDF (Earliest Deadline First)`: ưu tiên job có deadline sớm nhất.

So sánh được thực hiện trên cùng môi trường, cùng tập seeds, và cùng bộ metrics vận hành để kiểm tra: RL có mang lại lợi ích thực tế hơn rule-based hay không, và trong điều kiện nào.

## Tính năng
- Môi trường `Gymnasium` dạng event-driven cho MRTA.
- Huấn luyện PPO bằng `Stable-Baselines3`.
- Baseline heuristic:
  - Nearest-Available (NA)
  - Earliest Deadline First (EDF)
- Đánh giá với nhiều random seeds và thống kê `mean ± std`.
- Vẽ biểu đồ so sánh các phương pháp.

## Cấu trúc
- `envs/`: môi trường warehouse MRTA
- `baselines/`: heuristic baselines
- `train/`: huấn luyện + đánh giá + tổng hợp metrics
- `viz/`: biểu đồ tổng kết
- `results/`: output CSV, model, plots
- `scripts/`: script chạy nhanh

## Cài đặt
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

## Chạy nhanh
```bash
bash scripts/run_quickstart.sh
```
Hoặc đặt tên run để dễ theo dõi:
```bash
bash scripts/run_quickstart.sh exp1
```
Mỗi lần chạy sẽ lưu ở `results/runs/<run_id>/` và không ghi đè run trước.

## Tune nhiều cấu hình tự động
```bash
bash scripts/tune_grid.sh
```
Tùy chọn:
```bash
bash scripts/tune_grid.sh 80000 20
```
- Tham số 1: `timesteps`
- Tham số 2: `episodes`
- Có thể set biến môi trường trước khi chạy:
  - `N_ENVS` (mặc định 4)
  - `SEEDS` (mặc định `"0 1 2 3 4"`)
  - `BASE_TAG` (prefix tên run)
- Script sẽ tự tạo thêm file tổng hợp:
  - `results/runs/<BASE_TAG>_summary.csv`
  - Đồng thời in ra best run theo throughput / mean tardiness / p95 tardiness.

## Chạy đầy đủ
Huấn luyện PPO:
```bash
python -m train.train_ppo \
  --total-timesteps 200000 \
  --n-envs 4 \
  --model-path results/runs/exp_full/ppo_mrta \
  --alpha-lateness 0.05 \
  --beta-distance 0.02 \
  --gamma-congestion 0.03
```

Đánh giá PPO + baselines:
```bash
python -m train.evaluate \
  --episodes 30 \
  --seeds 0 1 2 3 4 \
  --model-path results/runs/exp_full/ppo_mrta.zip \
  --out-csv results/runs/exp_full/metrics.csv \
  --alpha-lateness 0.05 \
  --beta-distance 0.02 \
  --gamma-congestion 0.03
```

Vẽ biểu đồ:
```bash
python -m viz.plot_results \
  --csv results/runs/exp_full/metrics.csv \
  --out results/runs/exp_full/summary.png
```

## Metrics được báo cáo
- `Throughput (jobs / 1000 time units)`:
  - Số job hoàn thành chuẩn hóa theo 1000 đơn vị thời gian mô phỏng.
  - Cao hơn là tốt hơn.
- `Mean tardiness`:
  - Trung bình độ trễ deadline trên các job đã hoàn thành: `max(0, completed_at - deadline)`.
  - Thấp hơn là tốt hơn.
- `P95 tardiness`:
  - Phân vị 95% của tardiness (đo tail delay, phản ánh trường hợp xấu).
  - Thấp hơn là tốt hơn, rất quan trọng cho SLA.
- `Average travel distance per job`:
  - Quãng đường trung bình robot di chuyển để hoàn thành một job.
  - Thấp hơn thường tốt hơn (tiết kiệm năng lượng, giảm hao mòn), nhưng có thể trade-off với throughput.
- `Congestion rate`:
  - Proxy mật độ robot tại các điểm pickup (xấp xỉ, không phải va chạm vật lý thật).
  - Thấp hơn là tốt hơn.
- `Robot utilization (%)`:
  - Tỷ lệ thời gian robot ở trạng thái bận so với tổng thời gian khả dụng.
  - Cao hơn thường tốt hơn, nhưng quá cao có thể đi kèm tăng tardiness nếu quá tải.

Cách đọc kết quả nhanh:
- Nếu mục tiêu là năng suất: ưu tiên `throughput`, vẫn kiểm tra `p95 tardiness` để tránh tail delay quá xấu.
- Nếu mục tiêu là đúng hạn/SLA: ưu tiên `mean tardiness` và `p95 tardiness`, chấp nhận giảm một phần throughput.

## Tham số đã tune và ý nghĩa
- `alpha-lateness`: trọng số phạt trễ deadline.
  - Tăng `alpha` => policy ưu tiên đúng hạn hơn, thường giảm throughput.
- `beta-distance`: trọng số phạt quãng đường di chuyển.
  - Tăng `beta` => giảm xu hướng nhận job xa, có thể giảm jobs hoàn thành.
- `gamma-congestion`: trọng số phạt congestion proxy.
  - Tăng `gamma` => tránh dồn robot vào cùng vùng; trong các run hiện tại chỉ số congestion chưa phân biệt mạnh.

## Kết quả tune đã đạt được
Nguồn: `results/runs/deadline_balance_v1_summary.csv`

| config | throughput | mean tardiness | p95 tardiness | avg dist/job | utilization |
|---|---:|---:|---:|---:|---:|
| `a0.05 b0.02 g0.03` | 15.17 | 147.34 | 503.96 | 26.51 | 6.70 |
| `a0.08 b0.03 g0.03` | 14.38 | 118.44 | 444.89 | 26.16 | 6.27 |
| `a0.08 b0.04 g0.03` | 13.15 | 153.31 | 504.85 | 26.66 | 5.83 |
| `a0.08 b0.05 g0.03` | 11.46 | 97.69 | 360.76 | 26.23 | 5.00 |
| `a0.10 b0.04 g0.05` | 6.33 | 24.20 | 96.24 | 27.35 | 2.86 |

Nguồn: `results/runs/balance_v2_summary.csv`

| config | throughput | mean tardiness | p95 tardiness | avg dist/job | utilization |
|---|---:|---:|---:|---:|---:|
| `a0.09 b0.05 g0.03` | 7.07 | 5.53 | 25.80 | 27.33 | 3.21 |
| `a0.10 b0.04 g0.05` | 6.37 | 12.97 | 52.61 | 26.59 | 2.81 |
| `a0.08 b0.05 g0.03` | 9.98 | 53.08 | 220.66 | 26.24 | 4.36 |
| `a0.10 b0.05 g0.05` | 11.25 | 82.35 | 341.22 | 26.39 | 4.95 |
| `a0.11 b0.05 g0.05` | 12.16 | 129.78 | 463.51 | 26.69 | 5.40 |

## Nhận xét
- Các kết quả thể hiện trade-off rõ ràng giữa `throughput` và `tardiness`:
  - penalty nhẹ (`alpha/beta` thấp) => throughput cao nhưng trễ nhiều.
  - penalty mạnh (`alpha/beta/gamma` cao) => trễ giảm mạnh nhưng throughput giảm.
- Cấu hình nên dùng tùy KPI:
  - Ưu tiên deadline: `a0.09 b0.05 g0.03` (mean/p95 tardiness tốt nhất trong các run đã thử).
  - Ưu tiên cân bằng deadline + năng suất: `a0.08 b0.05 g0.03`.
  - Ưu tiên throughput: `a0.05 b0.02 g0.03`.
- `congestion_rate` hiện gần 0 ở hầu hết run, cần cải tiến proxy nếu muốn coi congestion là KPI chính.

## Thử nghiệm và kết quả cuối
### Thiết lập thí nghiệm
- Train: PPO trên CPU, nhiều cấu hình reward (`alpha`, `beta`, `gamma`).
- Evaluate: so sánh `PPO` với `NA` và `EDF`.
- Mỗi run lưu riêng trong `results/runs/<run_id>/` để không ghi đè.

### Đợt tune 1: `deadline_balance_v1`
- Mục tiêu: khảo sát trade-off rộng từ throughput-first đến deadline-first.
- Kết quả:
  - Throughput cao nhất: `a0.05 b0.02 g0.03` (`15.17`)
  - Deadline tốt nhất: `a0.10 b0.04 g0.05` (`mean tardiness 24.20`, `p95 96.24`)

### Đợt tune 2: `balance_v2`
- Mục tiêu: tune tập trung quanh vùng cấu hình tốt.
- Kết quả:
  - Deadline tốt nhất: `a0.09 b0.05 g0.03` (`mean 5.53`, `p95 25.80`, throughput `7.07`)
  - Cân bằng tốt: `a0.08 b0.05 g0.03` (throughput cao hơn, tardiness vẫn giảm mạnh)

### Đánh giá cuối (ổn định hơn)
Nguồn: `results/runs/balance_v2_a0p08_b0p05_g0p03/metrics_eval50.csv`  
Thiết lập: `episodes=50`, `seeds=0..9`.

| Method | Throughput | Mean tardiness | P95 tardiness | Avg dist/job | Utilization |
|---|---:|---:|---:|---:|---:|
| PPO | 10.214 | 56.968 | 228.905 | 26.556 | 4.521 |
| NA  | 11.690 | 118.846 | 388.143 | 16.738 | 3.300 |
| EDF | 5.138  | 108.290 | 318.446 | 18.470 | 1.601 |

### Kết luận thực nghiệm
- So với `NA`, PPO giảm trễ rõ rệt:
  - Mean tardiness giảm khoảng `52%`.
  - P95 tardiness giảm khoảng `41%`.
- So với `EDF`, PPO gần như gấp đôi throughput và vẫn có tardiness tốt hơn.
- Đổi lại, PPO vẫn có `avg_distance_per_job` cao hơn heuristic.
- Cấu hình đề xuất cho triển khai/báo cáo: `a0.08 b0.05 g0.03` (cân bằng tốt giữa năng suất và độ đúng hạn).
