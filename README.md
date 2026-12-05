# Quantization-Aware Distillation for SLMs

> ⚠️ **Work in progress.**


An independent study of whether a small language model trained with knowledge distillation and simulated low-bit quantization at the same time ends up better than one that is distilled first and quantized afterwards.

---
## Motivation:
Usually, small deployable code models are produced by distilling a larger teacher into a smaller student at full precision, then post-training-quantize the student. 
The student never sees the quantization noise while it is learning, so it has no opportunity to settle into weights where rounding/quantization hurts the least.

Through this project, I am trying to explore an alternative; applying fake quantization inside the distillation training loop so the student simultaneously learns from the teacher and adapts to quantization noise simultaneously.

The full forward pass sees quantized weights; gradients flow back to latent full-precision weights through a straight-through estimator. The question is whether absorbing quantization error during distillation beats absorbing it afterwards.

The first testbed is code generation in Python. Three regimes are compared under identical data and step budgets:-  plain distillation, quantization-aware distillation at 8 and 4 bits, and LoRA distillation across `Qwen2.5-Coder` (32B / 7B teachers → 3B student) and `deepseek-coder` (33B / 6.7B teachers → 1.3B student).

---

## Pipeline
 
```
 codeparrot-clean (streaming)
          │
          ▼
 dataset curation          normalize → dedup → AST validity → token count
 dataset_streaming.py      → length bucket → per-repo cap → reservoir sample
          │
          ▼
 teacher logit caching     frozen teacher, single forward pass,
 distill_caching.py        top-K logits + indices to disk
          │
          ▼
 student training          L = α·T²·KL(student ‖ teacher) + (1-α)·CE
 distillation.py           fake quantization on every nn.Linear except lm_head,
 QAT*.py / LoRA.py         straight-through estimator for the backward pass
          │
          ▼
 hard quantization         latent weights → quantized weights before eval
          │
          ▼
 evaluation                HumanEval / HumanEval+ / MBPP / MBPP+, pass@1
```

Run on 2–3 × NVIDIA RTX 6000 Ada; the 7B configurations use DeepSpeed ZeRO-3 with CPU
offload.
 
---

## Repository contents
 
| | |
|---|---|
| `dataset_streaming.py`, `distill_caching.py` | data curation and teacher logit caching |
| `distillation.py`, `QAT.py`, `QAT-4bit.py`, `LoRA.py` | single-GPU training regimes |
| `KD-parallel.py`, `QAT-parallel.py`, `ds_config_zero3.json` | multi-GPU (ZeRO-3) variants |
| `eval_humaneval.ipynb`, `eval_mbpp.ipynb` | EvalPlus harnesses |
| `*.jsonl` | raw generations and per-problem outcomes |
 
Stack: PyTorch · Transformers · PEFT · DeepSpeed · bitsandbytes · EvalPlus · W&B

## Related work
 
- Antonio Polino, Razvan Pascanu, Dan Alistarh, *Model Compression via Distillation and Quantization*, (arXiv:1802.05668, 2018)
- NVIDIA, *Quantization-Aware Distillation* (arXiv:2601.20088, 2026) 
- Bakbergen Ryskulov, Iker García-Ferrero, David Montero, David Jansen, Ali Hashemi, Jezabel R. Garcia, Antonio Tiene, Román Orús, *Quantization-Aware Healing* (arXiv:2608.20953, 2026)
- Zechun Liu, Barlas Oguz, Changsheng Zhao, Ernie Chang, Pierre Stock, Yashar Mehdad, Yangyang Shi, Raghuraman Krishnamoorthi, Vikas Chandra, *LLM-QAT: Data-Free Quantization Aware Training for Large Language Models*, (	arXiv:2305.17888, 2023)
- Dayou Du, Yijia Zhang, Shijie Cao, Jiaqi Guo, Ting Cao, Xiaowen Chu, Ningyi Xu, *BitDistiller: Unleashing the Potential of Sub-4-Bit LLMs via Self-Distillation* (arXiv:2402.10631, 2024) 
 
This project was started before the 2026 papers appeared and overlaps with them. It is
not positioned as novel.

---
 
## Status
 
The project is on hold as I'm working on my Master's thesis.


 
