# Reinforcement Learning for Multi-Robot Task Allocation (MRTA)

Dự án RL ứng dụng cho bài toán phân công nhiệm vụ đa robot trong kho vận, không cần mô phỏng Gazebo.

## Tính năng
- Môi trường `Gymnasium` dạng event-driven cho MRTA.
- Huấn luyện PPO bằng `Stable-Baselines3` (CPU-friendly).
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

## Chạy đầy đủ
Huấn luyện PPO:
```bash
python -m train.train_ppo --total-timesteps 200000 --n-envs 4 --model-path results/ppo_mrta
```

Đánh giá PPO + baselines:
```bash
python -m train.evaluate --episodes 30 --seeds 0 1 2 3 4 --model-path results/ppo_mrta.zip --out-csv results/metrics.csv
```

Vẽ biểu đồ:
```bash
python -m viz.plot_results --csv results/metrics.csv --out results/summary.png
```

## Metrics được báo cáo
- Throughput (jobs / 1000 time units)
- Mean tardiness
- P95 tardiness
- Average travel distance per job
- Congestion rate
- Robot utilization (%)

## Ghi chú hiệu năng (CPU)
- Máy không có GPU vẫn chạy tốt.
- Có thể giảm `total-timesteps` và `n-envs` để chạy nhanh hơn.
- Mặc định policy MLP nhỏ để tối ưu thời gian train trên CPU.
