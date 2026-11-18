# OmniDetect-27B

在 `vlm_methods` 目录执行：

```bash
pip install -r omnidetect/requirements.txt
CUDA_VISIBLE_DEVICES=0 python omnidetect/evaluate.py \
  --benchmark ../benchmark --model-path /path/to/Qwen3.8-27B \
  --weights /path/to/omnidetect_adapter --output outputs/omnidetect
```

`--weights` 目录须包含 `adapter_model.safetensors`（LoRA 和词级分类头）。单卡推理建议使用 80 GB 显存显卡。

每个词使用最后一个 subtoken 的最终层表示，经分类头输出幻觉概率；阈值固定为 0.40。`--generator` 限定响应生成器，`--limit 8` 检查少量样本。

输出 `predictions.jsonl` 和 `metrics.json`，包含原始逐词 F1、Precision、Recall、Accuracy、AUROC、AP。
