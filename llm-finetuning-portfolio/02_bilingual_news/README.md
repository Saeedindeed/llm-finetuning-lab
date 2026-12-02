# Bilingual News Summarization — English and Arabic

[Published LoRA adapter](https://huggingface.co/SaeedBasheir/Qwen3-1.7B-Bilingual-News) · [Training notebook](finetune.ipynb) · [Dataset](data/) · [Portfolio](../../README.md)

## Objective

I designed an experiment to generate two faithful news summaries from a single article: one in English and one in Arabic, each containing 40–45 words.

## Data and training

I use 96 AI-assisted synthetic articles representing 48 fictional events. Both language versions of a story remain in the same split to prevent cross-language leakage. My training uses 4-bit QLoRA with assistant-only loss and validation-based checkpoint selection.

| Setting | Actual run |
|---|---:|
| Base model | Qwen3-1.7B (Unsloth 4-bit) |
| Train / validation / test | 72 / 12 / 12 |
| Epochs | 2 |
| Learning rate | 1e-4 |
| LoRA rank / alpha | 8 / 16 |
| Context limit | 1024 |
| Optimizer steps | 36 |
| Training runtime | 59.9 s |
| Best validation loss | 0.848739 (step 36) |

## Held-out results

| Metric | Base | Fine-tuned |
|---|---:|---:|
| Exact output format | 1/12 (8.3%) | 12/12 (100%) |
| English 40–45 words | 0/12 | 2/12 |
| Arabic 40–45 words | 0/12 | 3/12 |
| Both lengths correct | 0/12 | 2/12 |
| English ROUGE-L F1 | 0.0333 | 0.6144 |
| Arabic ROUGE-L F1 | 0.0108 | 0.4702 |

I observed a strong improvement in format compliance. Length control remains incomplete. The evaluator assigns zero overlap to format failures, so ROUGE-L gains partly reflect better formatting and are not independent evidence of factual accuracy.

## Actual output and error analysis

In the first held-out example, the fictional article describes a Monday announcement by an arts office, six walls for public art and a call for artists' proposals.

**Base model — English:**

> A statement was issued on Tuesday regarding a public art program. It was released by the Old Town Art Office and stated the goal is to support local artists and public art. The details mention six walls will host art pieces, and artists are asked to submit proposals. No additional information was provided about the implementation.

**Fine-tuned — English:**

> The fictional city's old town museum announced a public art program on Monday. The announcement said the goal is to support local artists and the public art. The announcement said six walls will host art exhibitions, and that artists should submit proposals. No further details were released.

The fine-tuned output corrects the day but substitutes a museum for the arts office. In another test article, the Arabic response substitutes decisions (القرارات) for rainfall readings. I therefore report structural improvement without claiming that factual fidelity has been solved.

## Reproduce and reuse

Open the notebook with a compatible GPU, using the existing dataset and shared evaluation utilities. I compare the same held-out inputs and decoding settings for the base and fine-tuned model. The exported results record the Hugging Face adapter URL; remote files have not been independently verified.

The dataset is small, fictional and template-driven. This is a controlled multilingual generation experiment rather than a benchmark for production news summarization.
