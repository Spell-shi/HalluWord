# Lyapunov Probe

`model.py`：模型结构；`evaluate.py`：测试入口。测试网络为 MLP + BiGRU，使用经导数正则化训练的参数。

在 `probe_methods` 目录执行：

```bash
python methods/lyapunov/evaluate.py --benchmark ../benchmark --model llava-v1.5-7b --features features/llava --checkpoint /path/to/lyapunov.pt --output outputs/lyapunov
```

更多参数见 `--help`；特征提取和指标说明见 [公共说明](../../README.md)。
