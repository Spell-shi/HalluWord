# OmniDetect-27B

[Hugging Face](https://huggingface.co/SnowRainsdy/OmniDetect-27B)

OmniDetect 使用 Qwen3.8-27B 的最后一层表示，通过 LoRA 和词级 Linear 分类头识别回答中的幻觉词。每个词取最后一个 subtoken 的表示，输出幻觉概率。

## 目录

```text
training/       数据准备、SFT 和 KL 蒸馏
inference/      词级幻觉检测评测
shared/         模型结构与词位置编码
configs/        训练和推理配置
requirements/   推理与训练依赖
```

## 安装

训练使用 Python 3.12 和 CUDA 版 PyTorch 2.8。在项目根目录执行：

```bash
pip install -e third_party/ms-swift
pip install -r vlm_methods/omnidetect/requirements/training.txt
pip install --no-build-isolation causal-conv1d==1.6.0
```

## 准备数据

输入目录包含 `train/` 和 `val/`，各自包含 `questions.jsonl`、`responses.jsonl` 和图片。问题中的 `reference_answer` 用于蒸馏教师输入。

```bash
python vlm_methods/omnidetect/training/prepare.py \
  --data-root /path/to/HalluWord_train_data \
  --benchmark /path/to/benchmark \
  --output data/omnidetect
```

`--exclude-generators Qwen3.5-4B` 可从训练和验证数据中排除指定响应生成器。

## SFT

```bash
torchrun --standalone --nproc_per_node=8 vlm_methods/omnidetect/training/train_sft.py \
  --train data/omnidetect/train.jsonl --val data/omnidetect/val.jsonl \
  --model-path /path/to/Qwen3.8-27B --output outputs/omnidetect_sft
```

使用词级 BCE 联合训练 LoRA 和分类头。默认训练 2 轮，每 500 步验证一次，有效 batch size 为 32。参数见 [configs/sft.json](configs/sft.json)。

## KL 蒸馏

```bash
torchrun --standalone --nproc_per_node=8 vlm_methods/omnidetect/training/train_kl.py \
  --train data/omnidetect/train.jsonl --val data/omnidetect/val.jsonl \
  --model-path /path/to/Qwen3.8-27B \
  --init-adapter /path/to/sft_checkpoint \
  --teacher-mode frozen --output outputs/omnidetect_kl
```

教师输入增加问题参考答案，学生输入为原图像、问题和回答。损失为词级 Bernoulli KL(教师‖学生)，教师分支停止梯度。`frozen` 固定初始化时的教师适配器和分类头；`online` 使用当前学生参数作为教师。默认训练 1 轮，每 200 步验证一次，参数见 [configs/kl.json](configs/kl.json)。

两个阶段均保存各次验证的逐词预测、分生成器指标、`history.json` 和 `curve.csv`。`best.json` 指向验证集最佳逐词 F1 的 checkpoint；阈值在 0.05–0.95 间以 0.05 为间隔选择，并同时记录固定阈值和 0.50 阈值的结果。

在上述训练命令中加入 `--check-data --check-encoding 6` 可检查数据划分和六条响应的词位置对齐；该检查使用单进程 `python` 执行。

## 测试

在 `vlm_methods` 目录执行：

```bash
CUDA_VISIBLE_DEVICES=0 python omnidetect/inference/evaluate.py \
  --benchmark /path/to/benchmark --model-path /path/to/Qwen3.8-27B \
  --weights /path/to/omnidetect_adapter --output outputs/omnidetect
```

`--weights` 目录包含 `adapter_model.safetensors`（LoRA 和词级分类头）。测试优先使用权重目录下的 `config.json`；`--config` 可指定配置。发布模型阈值为 0.40，训练产物使用对应验证阈值。单卡推理建议使用 80 GB 显存显卡。

`--generator` 限定响应生成器，`--limit 8` 检查少量样本。输出 `predictions.jsonl` 和 `metrics.json`，包含原始逐词 F1、Precision、Recall、Accuracy、AUROC、AP。
