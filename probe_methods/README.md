# 探针检测测试

`methods/` 下包含 `linear`、`mm`、`saplma`、`mlp`、`bigru`、`hal`、`cps`、`lyapunov` 八个目录，每种方法提供 `model.py`、`evaluate.py` 和使用说明。`omniprobe/` 提供跨模型测试入口；`halluword/` 为共享代码。

在本目录安装依赖：`pip install -r requirements.txt`。PyTorch/torchvision 按 CUDA 环境安装。

## 提取或复用特征

```bash
python -m halluword.extract --benchmark ../benchmark \
  --model llava-v1.5-7b --response-model llava-v1.5-7b \
  --model-path /path/to/llava --output features/llava
```

模型回放已有回答，提取语言解码器中间层的 post-token 状态。模型配置见 `configs/models.json`；`assets/replay_inputs.jsonl` 提供对应提示和 token 信息。

已有特征可直接传 `--features`，已有原始特征清单可传 `--feature-manifest`（格式见 `configs/cache_manifest.example.jsonl`）。InternVL2 提取需独立 Transformers 4.40.2 环境；InternVL3.5 使用其检查点兼容环境；GLM/Qwen3.5 使用支持相应架构的环境。

## 常规探针

```bash
python methods/mlp/evaluate.py --benchmark ../benchmark \
  --model llava-v1.5-7b --features features/llava \
  --checkpoint /path/to/mlp.pt --output outputs/mlp
```

替换方法目录和对应生成器权重即可。使用 `--limit 8` 可先检查少量样本。

## OmniProbe

```bash
python omniprobe/evaluate.py --benchmark ../benchmark \
  --model Qwen3.5-4B --features features/qwen35 \
  --checkpoint /path/to/source.pt --adapter /path/to/qwen35_adapter.pt \
  --output outputs/omniprobe
```

目标模型测试通过 `--adapter` 指定映射；LLaVA 源模型测试直接使用源探针。目标特征经映射进入源探针空间，沿用源阈值。

输出逐词预测及 F1、Precision、Recall、Accuracy、AUROC、AP。F1 为原始逐词 F1；每词概率由其对应 token 概率取平均。通过 `--model` 和 `--checkpoint` 选择对应生成器及探针。
