# Zero-shot VLM

在 `vlm_methods` 目录执行：

```bash
pip install -r zero_shot/requirements.txt
CUDA_VISIBLE_DEVICES=0 python zero_shot/evaluate.py \
  --benchmark ../benchmark --detector Qwen3-VL-8B-Instruct \
  --model-path /path/to/Qwen3-VL-8B-Instruct --output outputs/zero_shot
```

`configs/` 包含 Qwen2.5-VL-72B、Qwen3.8-27B、Qwen3.6-35B-A3B、Qwen3-VL-8B 的配置。较大模型可用 `--tensor-parallel-size` 指定卡数；`--generator` 限定响应生成器，`--limit 8` 检查少量样本。

提示词见 `prompt.txt`。`word_numbering.jsonl` 提供提示词中的词位置编号。模型输出转换为按 text/start/end 对应的逐词预测。

输出 `raw_outputs.jsonl`、`predictions.jsonl`、`metrics.json`。解析错误记录于 `errors.json` 并停止汇总指标。probability 字段记录 0/1 预测结果。
