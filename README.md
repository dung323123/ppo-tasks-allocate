# Reinforcement Learning for Multi-Robot Task Allocation (MRTA)

Dự án Reinforcement Learning (RL) ứng dụng cho bài toán **phân công nhiệm vụ đa robot (Multi-Robot Task Allocation - MRTA)** trong kho vận, tập trung vào **tầng ra quyết định cấp cao**, **không sử dụng mô phỏng vật lý (Gazebo)**.

---

## 1. Mục tiêu và phạm vi dự án

Hệ thống mô phỏng tầng **decision-making** cho một đội robot trong kho: tại mỗi thời điểm, quyết định **robot nào nhận job nào** nhằm tối ưu hiệu quả vận hành toàn cục.

Các mục tiêu thực tế:
- Tăng **throughput** (số job hoàn thành theo thời gian),
- Giảm **deadline tardiness** (đặc biệt là tail delay),
- Giảm lãng phí tài nguyên (robot idle, di chuyển không cần thiết),
- Học ra **policy phân công task** có thể tái sử dụng cho các bài toán **fleet orchestration / WES**.

---

## 2. PPO và chiến lược đánh giá

### 2.1 Thuật toán Reinforcement Learning

Dự án sử dụng **Proximal Policy Optimization (PPO)** - một thuật toán **policy-gradient** tối ưu trực tiếp policy:

\[
\pi(a \mid s)
\]

Điểm mạnh của PPO:
- Sử dụng **clipped objective** để giới hạn mức thay đổi policy mỗi lần update,
- Train ổn định hơn so với REINFORCE / vanilla policy gradient,
- Phù hợp với môi trường stochastic và action space rời rạc tương đối lớn.

Trong dự án này:
- **Input policy**: vector trạng thái hệ thống (robot state + top-K job + global signals),
- **Output policy**: phân phối xác suất trên action rời rạc `N*K + 1`  
  (gán robot-job hoặc `NO-OP`),
- **Objective**: tối đa tổng reward kỳ vọng, trong đó reward phản ánh trực tiếp các **KPI vận hành** (job done, lateness, distance, congestion).

Thuật toán được hiện thực bằng thư viện **Stable-Baselines3**, không cần implement PPO từ đầu.

---

### 2.2 Baseline để so sánh

PPO được so sánh với các heuristic chuẩn, phổ biến trong thực tế:

- **NA (Nearest-Available)**: robot rảnh gần pickup nhất nhận job,
- **EDF (Earliest Deadline First)**: ưu tiên job có deadline sớm nhất.

Tất cả phương pháp được:
- chạy trên **cùng môi trường**,
- cùng **random seeds**,
- đánh giá bằng **cùng bộ metrics vận hành**,

nhằm trả lời câu hỏi cốt lõi:  
**RL có mang lại lợi ích thực tế hơn rule-based hay không, và trong điều kiện KPI nào?**

---

## 3. Tính năng chính

- Môi trường **Gymnasium** dạng **event-driven** cho MRTA,
- Huấn luyện PPO bằng **Stable-Baselines3**,
- Heuristic baselines: NA, EDF,
- Đánh giá với nhiều random seeds, thống kê `mean ± std`,
- Grid-tuning reward parameters,
- Vẽ biểu đồ và tổng hợp kết quả tự động.

---

## 4. Cấu trúc thư mục

```text
envs/       # Môi trường warehouse MRTA
baselines/  # Heuristic baselines (NA, EDF)
train/      # Huấn luyện, đánh giá, tổng hợp metrics
viz/        # Vẽ biểu đồ và so sánh
results/    # CSV, model, plots theo từng run
scripts/    # Script chạy nhanh / grid tune
```

---

## 5. Cài đặt và chạy

### 5.1 Cài đặt môi trường

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

### 5.2 Chạy nhanh

```bash
bash scripts/run_quickstart.sh
```

Hoặc đặt tên run:

```bash
bash scripts/run_quickstart.sh exp1
```

Mỗi run được lưu riêng tại `results/runs/<run_id>/`, không ghi đè.

---

## 6. Grid tuning tự động

```bash
bash scripts/tune_grid.sh
```

Tùy chọn:

```bash
bash scripts/tune_grid.sh 80000 20
```

- Tham số 1: `timesteps`
- Tham số 2: `episodes`

Biến môi trường:
- `N_ENVS` (mặc định 4)
- `SEEDS` (mặc định `"0 1 2 3 4"`)
- `BASE_TAG` (prefix tên run)

Script tự sinh:
- `results/runs/<BASE_TAG>_summary.csv`
- Best run theo `throughput` / `mean tardiness` / `p95 tardiness`

---

## 7. Huấn luyện và đánh giá đầy đủ

### Huấn luyện PPO

```bash
python -m train.train_ppo \
  --total-timesteps 200000 \
  --n-envs 4 \
  --model-path results/runs/exp_full/ppo_mrta \
  --alpha-lateness 0.05 \
  --beta-distance 0.02 \
  --gamma-congestion 0.03
```

### Đánh giá PPO + baselines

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

### Vẽ biểu đồ

```bash
python -m viz.plot_results \
  --csv results/runs/exp_full/metrics.csv \
  --out results/runs/exp_full/summary.png
```

### Backfill metric dẫn xuất (không cần chạy lại)

```bash
.venv/bin/python -m train.backfill_distance_metric \
  --glob "results/runs/*/metrics*.csv"
```

---

## 8. Metrics được báo cáo

- **Throughput** (`jobs / 1000 time units`)
- **Mean tardiness**
- **P95 tardiness** (tail delay, quan trọng cho SLA)
- **Average travel distance per job**
- **Distance per time unit**

\[
\frac{\text{avg\_dist/job} \times \text{jobs\_done}}{\text{sim\_time}}
\]

- **Congestion rate** (proxy mật độ robot tại pickup)
- **Robot utilization (%)**

\[
100 \times \frac{\text{total busy time}}{n_{\text{robots}} \times \text{sim time}}
\]

---

## 9. Ý nghĩa tham số reward

- `alpha-lateness`: phạt trễ deadline  
  tăng `alpha` -> ưu tiên SLA hơn, throughput thường giảm

- `beta-distance`: phạt quãng đường  
  tăng `beta` -> hạn chế nhận job xa

- `gamma-congestion`: phạt congestion proxy  
  tăng `gamma` -> tránh dồn robot vào cùng vùng

---

## 10. Key Findings (Kết quả chính)

PPO thể hiện trade-off rõ ràng giữa throughput và tardiness:

- Reward nhẹ -> throughput cao nhưng trễ nhiều,
- Reward mạnh -> trễ giảm mạnh nhưng throughput giảm.

So với NA:
- PPO giảm mean tardiness ~52%,
- giảm P95 tardiness ~41%,
- đổi lại throughput giảm ~12-13% và distance tăng.

So với EDF:
- PPO gần như gấp đôi throughput,
- đồng thời có tardiness tốt hơn.

Diễn giải theo KPI:
- Nếu KPI ưu tiên SLA / deadline -> PPO là lựa chọn tốt hơn.
- Nếu KPI ưu tiên throughput tuyệt đối -> NA có thể phù hợp hơn.

---

## 11. Kết quả tune chi tiết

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

---

## 12. Kết quả đánh giá cuối (ổn định)

Thiết lập: `episodes=50`, `seeds=0..9`

| Method | Throughput | Mean tardiness | P95 tardiness | Avg dist/job | Dist/time | Utilization |
|---|---:|---:|---:|---:|---:|---:|
| PPO | 10.214 | 56.968 | 228.905 | 26.556 | 0.271 | 4.521 |
| NA  | 11.690 | 118.846 | 388.143 | 16.738 | 0.198 | 3.300 |
| EDF | 5.138  | 108.290 | 318.446 | 18.470 | 0.096 | 1.601 |

---

## 13. Limitations và Future Work

### Limitations

- Congestion proxy hiện còn yếu, chưa tạo signal phân biệt mạnh.
- Distance của PPO cao hơn heuristic do policy ưu tiên giảm tail tardiness.

### Future Work

- Thiết kế congestion metric mạnh hơn (density / edge-load / bottleneck),
- Thêm battery-aware scheduling,
- Hierarchical RL (dispatch + routing),
- Multi-objective optimization theo KPI.

---

## 14. Kết luận

Dự án cho thấy Reinforcement Learning (PPO) có thể mang lại lợi ích thực tế rõ ràng cho bài toán MRTA ở tầng ra quyết định cấp cao, ngay cả khi không mô phỏng vật lý.

Kết quả cho thấy RL không thay thế heuristic trong mọi KPI, nhưng là công cụ mạnh khi hệ thống cần cân bằng năng suất và SLA, đặc biệt trong môi trường động và nhiều tương tác.
