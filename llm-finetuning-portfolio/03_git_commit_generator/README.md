# Git Commit Message Generation — Qwen2.5-Coder

I wanted to turn a ticket identifier and a Git diff into a concise, standardized commit message. The model must preserve the ticket identifier, describe the actual change, and assign the correct category: feature, defect or poc.

## Data

I use 90 AI-assisted synthetic ticket-and-diff examples, evenly balanced across feature, defect and poc. Each example contains a unified diff excerpt and a reference commit message. The snippets are illustrative, not complete runnable patches. I split by category (72 train, 9 validation, 9 test) and use unique cases in each split.

## Approach

I use [unsloth/Qwen2.5-Coder-1.5B-Instruct-bnb-4bit](https://huggingface.co/unsloth/Qwen2.5-Coder-1.5B-Instruct-bnb-4bit) with 4-bit QLoRA, rank 8, alpha 16, assistant-only loss and validation-based checkpoint selection. The initial experiment configuration uses two epochs and a learning rate of 1e-4.

## Evaluation

I measure strict format compliance, ticket identifier accuracy, category accuracy, reference-description ROUGE-L F1 and exact match. A valid description can differ from its reference; token overlap is only a proxy for semantic accuracy. I inspect the generated descriptions against the actual diff.

## Reproduce and publish

Open [`finetune.ipynb`](finetune.ipynb) in Google Colab using a GPU runtime and upload the portfolio ZIP when prompted. I publish the selected adapter only after evaluating its responses. The notebook generates the final README, model card, loss chart and paired predictions using the actual run.

**Status:** The dataset and notebook are prepared; GPU training and publication are not yet verified.
