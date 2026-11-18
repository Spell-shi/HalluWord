# MLP + BiGRU

`model.py`：模型结构；`evaluate.py`：测试入口。
在 `probe_methods` 目录执行：

```bash
python methods/bigru/evaluate.py --benchmark ../benchmark --model llava-v1.5-7b --features features/llava --checkpoint /path/to/bigru.pt --output outputs/bigru
```

更多参数见 `--help`；特征提取和指标说明见 [公共说明](../../README.md)。
