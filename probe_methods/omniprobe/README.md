# OmniProbe

在 `probe_methods` 目录执行：

```bash
python omniprobe/evaluate.py --benchmark ../benchmark --model Qwen3.5-4B --features features/qwen35 --checkpoint /path/to/source.pt --adapter /path/to/target_adapter.pt --output outputs/omniprobe
```

目标模型测试使用源探针和对应映射；LLaVA 源模型测试直接使用源探针。检测输入为响应生成器的隐藏状态。更多说明见 [公共说明](../README.md)。
