# LLM Fine-Tuning Portfolio

**Three practical use cases. One end-to-end fine-tuning workflow.**

I trained and evaluated three language models to explore how fine-tuning can improve customer-service responses, multilingual summarization and developer workflows. I built AI-assisted synthetic datasets, compared the original models with their fine-tuned versions, and published reusable model adapters on Hugging Face.

**Tools:** Python · PyTorch · QLoRA · Unsloth · Hugging Face · Google Colab · Kaggle

## Results at a glance

| Use case | Before | After |
|---|---:|---:|
| Customer service — average response length | 56.59 words | **13.27 words** |
| Bilingual news — correct output format | 1/12 | **12/12** |
| Git commit generation — correct output format | 1/9 | **9/9** |
| Git commit generation — correct category | 6/9 | **9/9** |

## 01 — Pizza Palace | Customer Service

**Situation:** General-purpose language models can give unnecessarily long responses to simple customer inquiries.

**Task:** I wanted to adapt Qwen3-4B into a concise, warm and helpful restaurant assistant.

**Action:** I prepared synthetic conversations covering ten customer-service situations, fine-tuned the model using QLoRA, identified overfitting in my initial experiment and evaluated a follow-up run using 44 held-out assistant turns.

**Result:** Average response length decreased by **76.5%**, from 56.59 to 13.27 words. Some responses lost useful detail, so improved concision does not yet establish better hospitality.

[Project & examples](llm-finetuning-portfolio/01_pizza_palace/) · [Notebook](llm-finetuning-portfolio/01_pizza_palace/finetune.ipynb) · [Hugging Face model](https://huggingface.co/SaeedBasheir/Qwen3-4B-Pizza-Hospitality)

## 02 — Bilingual News Summarization | Multilingual Content

**Situation:** Generating consistent Arabic and English summaries in a predefined format can be challenging for a general-purpose model.

**Task:** I wanted Qwen3-1.7B to produce an English and an Arabic summary, each containing 40–45 words.

**Action:** I prepared 96 synthetic articles representing 48 fictional events, kept translations of the same event together when splitting the dataset, fine-tuned the model and compared its outputs on 12 held-out articles.

**Result:** Correct bilingual output format increased from **8.3% to 100%**. Both summaries met the word-count requirement in 2 of 12 cases; factual accuracy and length control still need improvement.

[Project & examples](llm-finetuning-portfolio/02_bilingual_news/) · [Notebook](llm-finetuning-portfolio/02_bilingual_news/finetune.ipynb) · [Hugging Face model](https://huggingface.co/SaeedBasheir/Qwen3-1.7B-Bilingual-News)

## 03 — Git Commit Generator | Developer Automation

**Situation:** Inconsistent commit messages make it harder to track changes and understand development history.

**Task:** I wanted Qwen2.5-Coder-1.5B to generate standardized commit messages from a ticket ID and Git diff, including the correct change category.

**Action:** I prepared 90 synthetic examples covering features, defects and proofs of concept, fine-tuned the model and compared its outputs on nine held-out examples.

**Result:** Correct output format increased from **11.1% to 100%**, and category accuracy improved from **66.7% to 100%**. Both models preserved all ticket IDs. Some generated descriptions still lacked specificity.

**Example of an actual fine-tuned output:**

```text
JIRA-2479: Visualize feature labels in an experiment plot

Category: poc
```

[Project & examples](llm-finetuning-portfolio/03_git_commit_generator/) · [Notebook](llm-finetuning-portfolio/03_git_commit_generator/finetune.ipynb) · [Hugging Face model](https://huggingface.co/SaeedBasheir/Qwen2.5-Coder-1.5B-Commit-Generator)

## My workflow

1. Define the use case and desired model behavior.
2. Prepare and split a task-specific dataset.
3. Fine-tune a model using resource-efficient QLoRA.
4. Monitor training and select a checkpoint using validation loss.
5. Compare the base and fine-tuned models on unseen examples.
6. Publish the adapters and document results and limitations.

[Detailed methodology and reproduction instructions](llm-finetuning-portfolio/README.md) · [Training loss chart](assets/pizza-training-loss.svg)

## What I learned

Fine-tuning can improve specific response patterns without retraining the entire model. However, lower loss and better formatting do not necessarily mean better factual accuracy or usefulness.

These are completed hands-on experiments using small synthetic datasets, not production benchmarks. The Pizza Palace follow-up used a 370-conversation dataset, different from the original 390-conversation experiment. All three model URLs are recorded in the exports; remote adapter contents have not been independently verified.

I developed these projects as an extension of classroom exercises, adapting the datasets, evaluation and publishing workflow for my portfolio.
