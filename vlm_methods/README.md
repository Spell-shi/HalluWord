# VLM 幻觉检测

- [zero_shot/](zero_shot/README.md)：固定提示词的 VLM 检测。
- [omnidetect/](omnidetect/README.md)：OmniDetect-27B 训练、蒸馏和测试。
- `common/`：公共数据读取、图片处理与指标。

两种方法均使用相邻 `../benchmark`，输入图片、问题和原生回答。

统一报告原始逐词 F1、Precision、Recall、Accuracy，以及各响应生成器分项。OmniDetect 额外报告 AUROC、AP；zero-shot 仅输出硬选择，AUROC/AP 为 null。
