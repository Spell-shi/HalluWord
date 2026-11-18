# HalluWord 幻觉词检测数据集

包含 1,500 道图文问答题，以及六个视觉语言模型生成的 9,000 条回答。回答保留原文，并提供 87,471 个词级标注，其中 7,463 个标为幻觉词。

图片分为 AI 生成与非 AI 生成两组，各 750 道题。题目来自 A-OKVQA、MMVP、CV-Bench、HaloQuest 和 VHTest，覆盖数量、空间关系、存在性、颜色、形状、文字识别、大小、识别、动作与状态、推理与知识十类问题。

## 获取图片

[Hugging Face 数据集](https://huggingface.co/datasets/SnowRainsdy/HalluWord)

在项目根目录执行：

```bash
pip install datasets huggingface_hub
hf auth login
python benchmark/download_images.py
```

也可通过 `--parquet /path/to/data/test-*.parquet` 读取已下载的 Parquet 文件。

## 文件说明

- `images/`：1,500 张图片。
- `questions.jsonl`：题目、图片路径、来源、问题类别和参考答案，每行一道题。
- `responses.jsonl`：模型原始回答及对应词级标签，每行一条回答。

两个数据文件通过 `question_id` 关联；每道题对应六个模型的回答。图片路径相对于本目录。

## 题目字段

| 字段 | 含义 |
|---|---|
| question_id | 题目唯一标识 |
| source | 来源数据集 |
| question_type | 问题类别 |
| image_origin | aigc：AI 生成；non_aigc：非 AI 生成 |
| image_path | 图片相对路径 |
| question | 问题原文 |
| reference_answer | 来源数据提供的问题参考答案及相关信息 |

## 回答与标签字段

| 字段 | 含义 |
|---|---|
| response_id | 回答唯一标识 |
| question_id | 所属题目 |
| model | 生成回答的模型名称 |
| answer | 模型回答原文 |
| words | 已标注词的列表 |
| words[].text | 词的原文 |
| words[].start / end | 在回答原文中的字符区间，从 0 开始，包含起点、不包含终点 |
| words[].label | 1：幻觉；0：非幻觉 |

字符位置以 Python 字符串索引为准。读取时应保留回答中的大小写、空格及标点；`words` 列表定义词级评测范围。
