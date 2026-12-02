# Git Commit Message Generation — Qwen2.5-Coder

[Published adapter](https://huggingface.co/SaeedBasheir/Qwen2.5-Coder-1.5B-Commit-Generator) · [Notebook](finetune.ipynb) · [Dataset](data/) · [Portfolio](../../README.md)

## Objective

I wanted to turn a ticket identifier and Git diff into a concise, standardized commit message that preserves the ticket ID, describes the change and classifies it as feature, defect or poc.

## Data and training

I used 90 AI-assisted synthetic ticket-and-diff examples, balanced across the three categories. The diffs are illustrative snippets rather than complete runnable patches.

| Setting | Actual experiment |
|---|---|
| Base | unsloth/Qwen2.5-Coder-1.5B-Instruct-bnb-4bit |
| Train / validation / test | 72 / 9 / 9 |
| Method | 4-bit QLoRA, assistant-only SFT |
| Rank / alpha | 8 / 16 |
| Learning rate | 1e-4 |
| Context length | 512 |
| Epochs / steps | 2 / 36 |
| Training runtime | 50.0879 s |
| Best validation loss | 0.724885 (step 36) |

Validation loss declined at every recorded evaluation from 1.143212 at step 5 to 0.724885 at step 36.

## Evaluation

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

## Actual before-and-after example

**Ticket:** JIRA-2479

```diff
--- a/experiments/plot.py
+++ b/experiments/plot.py
@@ -1 +1,2 @@
-# placeholder
+plt.scatter(features[:, 0], features[:, 1], c=labels)
+plt.show()
```

**Base:**

```text
JIRA-2479: Added scatter plot of features with labels using matplotlib. Category: feature
```

**Fine-tuned:**

```text
JIRA-2479: Visualize feature labels in an experiment plot

Category: poc
```

The adapted model follows the expected blank-line separator and correctly recognizes an experimental change as a proof of concept.

## Error analysis

For REQ-2496, the diff prints token lengths on sample texts. The tuned model wrote “Measure tokenizer performance on sample texts,” which is less specific than the reference “Measure token lengths on example texts.” For REQ-1748, “Handle uncommitted transactions gracefully” omits the rollback on commit failure. Format and category compliance do not guarantee precise descriptions.

## Reproduce and reuse

Open the notebook with a compatible GPU, use the packaged data and run cells in order. I compare identical held-out inputs and deterministic decoding for the base and tuned models. The adapter URL was recorded in the run export; the remote weights have not been independently inspected.

This is a controlled developer-tooling experiment, not a production-ready commit generator.
