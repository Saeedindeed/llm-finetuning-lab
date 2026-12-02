# LLM Fine-Tuning Portfolio

**Parameter-efficient adaptation for customer service, multilingual NLP and developer automation.**

I completed three applied fine-tuning experiments to explore how open-weight language models can learn different behaviors and output requirements using supervised fine-tuning (SFT). My focus is on training efficiently, comparing the adapted models against their original baselines, and documenting what works and what does not.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?logo=huggingface&logoColor=black) ![QLoRA](https://img.shields.io/badge/QLoRA-4--bit-555) ![Colab](https://img.shields.io/badge/Google%20Colab-T4%20GPU-F9AB00?logo=googlecolab&logoColor=white)

## Projects at a glance

| Project | Objective | Base model | Status |
|---|---|---|---|
| [01 · Pizza Palace](llm-finetuning-portfolio/01_pizza_palace/) | Empathetic, natural and grounded customer service | Qwen3-4B | Trained; [Hub model](https://huggingface.co/SaeedBasheir/Qwen3-4B-Pizza-Hospitality) |
| [02 · Bilingual News](llm-finetuning-portfolio/02_bilingual_news/) | English and Arabic summaries, 40–45 words each | Qwen3-1.7B | Trained; [Hub model](https://huggingface.co/SaeedBasheir/Qwen3-1.7B-Bilingual-News) |
| [03 · Git Commit Generator](llm-finetuning-portfolio/03_git_commit_generator/) | Ticket-aware, categorized commit messages | Qwen2.5-Coder-1.5B-Instruct | Trained; [Hub model](https://huggingface.co/SaeedBasheir/Qwen2.5-Coder-1.5B-Commit-Generator) |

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

**Follow-up experiment:** I trained for two epochs at a learning rate of 1e-4 on the 370-conversation fallback split (290/40/40). Validation loss declined from 2.582706 at step 10 to 1.564539 at step 74; training took 146.7 seconds. This different split prevents a direct comparison of absolute loss across the two runs.

| Held-out metric (44 assistant turns) | Base | Fine-tuned |
|---|---:|---:|
| Mean response length (words) | 56.59 | 13.27 |

**76.5% shorter responses.** I observed more concise replies, but concision alone does not establish better hospitality. In some cases the model lost useful detail or repeated a question. See the [actual response examples and limitations](llm-finetuning-portfolio/01_pizza_palace/README.md).

[Notebook](llm-finetuning-portfolio/01_pizza_palace/finetune.ipynb) · [Dataset](llm-finetuning-portfolio/01_pizza_palace/data/) · [Reported metrics](llm-finetuning-portfolio/01_pizza_palace/results/experiment_001_reported.json) · [Published adapter on Hugging Face](https://huggingface.co/SaeedBasheir/Qwen3-4B-Pizza-Hospitality)

## 02 — Bilingual news summarization

I designed a multilingual experiment that generates a concise English summary and a concise Arabic summary from one news article. I enforce a 40–45-word target per language and group translations of the same fictional story in the same data split to prevent cross-language leakage.

**Dataset:** 96 AI-assisted examples from 48 fictional events.  
**Training:** 36 steps, 59.9 seconds, minimum measured validation loss 0.848739 (step 36).

| Held-out metric (12 articles) | Base | Fine-tuned |
|---|---:|---:|
| Exact output format | 8.3% | **100%** |
| English 40–45 words | 0% | 16.7% |
| Arabic 40–45 words | 0% | 25.0% |
| Both lengths correct | 0% | 16.7% |
| English ROUGE-L F1 | 0.0333 | 0.6144 |
| Arabic ROUGE-L F1 | 0.0108 | 0.4702 |

The model learned the requested structure, but length compliance and factual fidelity remain incomplete. ROUGE-L assigns zero to format failures, so the increase also reflects formatting improvements.

[Published adapter on Hugging Face](https://huggingface.co/SaeedBasheir/Qwen3-1.7B-Bilingual-News)

[Notebook](llm-finetuning-portfolio/02_bilingual_news/finetune.ipynb) · [Dataset](llm-finetuning-portfolio/02_bilingual_news/data/) · [Methodology](llm-finetuning-portfolio/02_bilingual_news/README.md)

## 03 — Structured Git commit generation

I designed a coding-model experiment to turn a ticket identifier and Git diff into a standardized commit message. The model must preserve the identifier, describe the change and assign the correct category.

```text
REQ-1748: Roll back the database session when a commit fails

Category: defect
```

*Illustrative reference format, not a measured model prediction.*

**Dataset:** 90 AI-assisted ticket-and-diff examples across feature, defect and poc.  
**Training:** 72 training examples, 9 validation and 9 test; 2 epochs, 36 optimizer steps, 50.1 seconds. Best measured validation loss: 0.724885 at step 36.

| Held-out metric (9 examples) | Base | Fine-tuned |
|---|---:|---:|
| Strict format compliance | 1/9 (11.1%) | **9/9 (100%)** |
| Ticket preservation, independent of format | 9/9 | 9/9 |
| Correct category, independent of format | 6/9 | **9/9** |
| Format-gated description ROUGE-L F1 | 0.0139 | 0.3074 |
| Exact reference match | 0/9 | 0/9 |

The original evaluator counts format failures as incorrect ticket and category predictions. I separately checked the actual outputs to distinguish structural compliance from content accuracy. The base model already preserved every ticket. Fine-tuning improved formatting and category selection, but the test set is small and some generated descriptions lose specificity.

[Published adapter on Hugging Face](https://huggingface.co/SaeedBasheir/Qwen2.5-Coder-1.5B-Commit-Generator)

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

These are controlled learning experiments, not production-ready systems. My datasets are small, fictional and AI-assisted, and some examples use repeated templates. The repository includes a 370-conversation Pizza Palace fallback split; the historical metrics above refer to the separate original 390-conversation run. I do not compare adapters across different test splits. The Pizza Palace follow-up and bilingual news results above are taken from the exported training and evaluation artifacts. The three follow-up experiments have completed training and held-out evaluation. The exported artifacts record all three Hub URLs; remote adapter files have not been independently verified.

I developed this portfolio as an extension of classroom fine-tuning exercises, adapting the tasks, datasets, evaluation and publishing workflow for my own portfolio.
