<h1 align="center">HalluWord</h1>

<p align="center">
  <b>A Benchmark for Word-Level Detection of Self-Generated Hallucinations in Vision-Language Models</b>
</p>

<p align="center">
  🤗 <a href="#training-data">Training Data</a>
  &nbsp; | &nbsp;
  📊 <a href="#benchmark">Benchmark</a>
  &nbsp; | &nbsp;
  🤖 <a href="#models">Models</a>
  &nbsp; | &nbsp;
  💻 <a href="#evaluation">Evaluation</a>
</p>

**HalluWord** brings together training data, a benchmark, and detection models for **word-level hallucination detection** across heterogeneous vision-language models. Native model responses preserve naturally occurring errors, while word-level labels support fine-grained localization and cross-model detector evaluation.

## 🤗 Dataset

<a id="training-data"></a>

### Training Data

Native responses from six heterogeneous VLMs with word-level hallucination annotations, supporting supervised detector training and cross-model transfer research.

<a id="benchmark"></a>

### Benchmark

**1,500 shared image–question pairs · 9,000 responses · 6 VLMs**

The benchmark spans five source datasets and ten question categories, with an equal split of AI-generated and non-AI-generated images. It contains 87,471 annotated word units with binary labels and character spans.

<a id="models"></a>

### Models

- **OmniProbe:** aligns heterogeneous hidden states to reuse a frozen source probe across VLMs.
- **OmniDetect:** uses a shared post-trained VLM to detect hallucinated words in responses from different generators.

## 📂 Project Structure

```text
benchmark/                 Questions, responses, word labels, and data documentation
probe_methods/
  methods/                 Eight conventional probe methods
  omniprobe/               OmniProbe evaluation
  halluword/               Shared feature extraction and evaluation utilities
vlm_methods/
  zero_shot/               Prompt-based VLM evaluation
  omnidetect/              OmniDetect evaluation
  common/                  Shared data loading and metrics
```

<a id="evaluation"></a>

## 💻 Evaluation

| Method | Instructions |
|---|---|
| Linear, MM, SAPLMA, MLP, BiGRU, HalLocalizer, CPS, Lyapunov | [Probe evaluation](probe_methods/README.md) |
| OmniProbe | [Cross-model evaluation](probe_methods/omniprobe/README.md) |
| Zero-shot VLMs | [Prompt-based evaluation](vlm_methods/zero_shot/README.md) |
| OmniDetect | [OmniDetect evaluation](vlm_methods/omnidetect/README.md) |

Follow the installation and test commands in each method's guide. Probe methods use the response generator's hidden states; VLM-based detectors take the image, question, and existing response as input.

Evaluation reports **standard word-level F1**, precision, recall, and accuracy, with AUROC and AP for continuous detector scores. Results are reported separately for each response generator.
