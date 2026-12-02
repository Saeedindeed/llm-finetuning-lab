# LLM Fine-Tuning Portfolio

**Parameter-efficient adaptation for customer service, multilingual NLP and developer automation.**

I built three applied fine-tuning experiments to explore how open-weight language models can learn different behaviors and output requirements using supervised fine-tuning (SFT). My focus is on training efficiently, comparing the adapted models against their original baselines, and documenting what works and what does not.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?logo=huggingface&logoColor=black) ![QLoRA](https://img.shields.io/badge/QLoRA-4--bit-555) ![Colab](https://img.shields.io/badge/Google%20Colab-T4%20GPU-F9AB00?logo=googlecolab&logoColor=white)

## Projects at a glance

| Project | Objective | Base model | Status |
|---|---|---|---|
| [01 · Pizza Palace](llm-finetuning-portfolio/01_pizza_palace/) | Empathetic, natural and grounded customer service | Qwen3-4B | Trained; [Hub model](https://huggingface.co/SaeedBasheir/Qwen3-4B-Pizza-Hospitality) |
| [02 · Bilingual News](llm-finetuning-portfolio/02_bilingual_news/) | English and Arabic summaries, 40–45 words each | Qwen3-1.7B | Training pending |
| [03 · Git Commit Generator](llm-finetuning-portfolio/03_git_commit_generator/) | Ticket-aware, categorized commit messages | Qwen2.5-Coder-1.5B-Instruct | Training pending |

## 01 — Behavioral fine-tuning

I wanted to improve how a restaurant assistant responds, not teach it a menu. I designed an AI-assisted synthetic dataset covering ten customer-service situations, including complaints and requests for help, with the aim of teaching warmth, concision and honest responses.

**Original training experiment**

| Metric | Observed result |
|---|---:|
| Conversations (train / validation / test) | 390 (310 / 40 / 40) |
| Trainable parameters | 16,515,072 (0.41%) |
| Training runtime | 3m 06s on NVIDIA Tesla T4 |
| Optimizer steps | 117 |
| Minimum measured validation loss | 1.345791 (step 80) |
| Final measured validation loss | 1.437141 (step 117) |

![Actual reported training and validation loss from Pizza Palace experiment 001](assets/pizza-training-loss.svg)

**What I learned:** Validation loss rose after step 80 even as training loss continued falling. I configured validation-based checkpoint selection and prepared a shorter, lower-learning-rate experiment to investigate overfitting. Loss alone does not prove improved hospitality; a paired response-quality comparison is still needed as public evidence.

[Notebook](llm-finetuning-portfolio/01_pizza_palace/finetune.ipynb) · [Dataset](llm-finetuning-portfolio/01_pizza_palace/data/) · [Reported metrics](llm-finetuning-portfolio/01_pizza_palace/results/experiment_001_reported.json) · [Published adapter on Hugging Face](https://huggingface.co/SaeedBasheir/Qwen3-4B-Pizza-Hospitality)

## 02 — Bilingual news summarization

I designed a multilingual experiment that generates a concise English summary and a concise Arabic summary from one news article. I enforce a 40–45-word target per language and group translations of the same fictional story in the same data split to prevent cross-language leakage.

**Dataset:** 96 AI-assisted examples from 48 fictional events.  
**Evaluation:** Format and word-count compliance, ROUGE-L for each language, and inspection of factual fidelity and fluency.

[Notebook](llm-finetuning-portfolio/02_bilingual_news/finetune.ipynb) · [Dataset](llm-finetuning-portfolio/02_bilingual_news/data/) · [Methodology](llm-finetuning-portfolio/02_bilingual_news/README.md)

## 03 — Structured Git commit generation

I designed a coding-model experiment to turn a ticket identifier and Git diff into a standardized commit message. The model must preserve the identifier, describe the change and assign the correct category.

```text
REQ-1748: Roll back the database session when a commit fails

Category: defect
```

*Illustrative reference format, not a measured model prediction.*

**Dataset:** 90 AI-assisted ticket-and-diff examples across feature, defect and poc.  
**Evaluation:** Exact ticket and category accuracy, format compliance, description overlap and manual inspection against the diff.

[Notebook](llm-finetuning-portfolio/03_git_commit_generator/finetune.ipynb) · [Dataset](llm-finetuning-portfolio/03_git_commit_generator/data/) · [Methodology](llm-finetuning-portfolio/03_git_commit_generator/README.md)

## How I approach fine-tuning

```mermaid
flowchart LR
    A[Task-specific data] --> B[4-bit base model]
    B --> C[LoRA and SFT]
    C --> D[Validation checkpoint]
    D --> E[Held-out comparison]
    E --> F[Publish adapter]
```

I keep the frozen base model in 4-bit precision and train small LoRA adapters. I use assistant-only loss masking to focus learning on desired responses, compare the same held-out inputs across models, and publish lightweight adapters instead of large merged weights.

The three notebooks share evaluation and documentation utilities, while keeping the core training code visible. See the [shared implementation](llm-finetuning-portfolio/shared/) and [reproduction instructions](llm-finetuning-portfolio/README.md).

## Reproduce an experiment

Open the relevant notebook in Google Colab with a T4 GPU. Download the repository archive, extract it and re-zip the inner `llm-finetuning-portfolio/` directory with that directory at the archive root. Upload this ZIP when prompted by the notebook. Run the cells in order; publishing is optional and requires a Hugging Face write token. Do not commit credentials or model weights.

## Scope and limitations

These are controlled learning experiments, not production-ready systems. My datasets are small, fictional and AI-assisted, and some examples use repeated templates. The repository includes a 370-conversation Pizza Palace fallback split; the historical metrics above refer to the separate original 390-conversation run. I do not compare adapters across different test splits. The news and Git experiments have not yet produced verified GPU results. The Hugging Face link was supplied after publishing; the exact uploaded checkpoint has not been independently verified.

I developed this portfolio as an extension of classroom fine-tuning exercises, adapting the tasks, datasets, evaluation and publishing workflow for my own portfolio.
