# Pizza Palace — Behavioral Fine-Tuning of Qwen3-4B

I wanted to adapt a general-purpose language model into a warm, empathetic restaurant assistant. The objective is behavioral adaptation, not memorization of menu facts. The model should be helpful without inventing prices, products or unauthorized compensation.

## Data

I previously trained on 390 AI-assisted synthetic conversations across ten behavioral categories (310 train, 40 validation, 40 test). The original split is preferred. The included fallback contains the 370 recovered expansion records (290/40/40); it is a different split and cannot be used to evaluate the previously trained adapter fairly. I use the original split when available and otherwise train from scratch on the fallback.

## Approach

I use [unsloth/Qwen3-4B](https://huggingface.co/unsloth/Qwen3-4B) with 4-bit QLoRA, rank 8, alpha 16, assistant-only loss and validation-based checkpoint selection. The initial experiment configuration uses two epochs and a learning rate of 1e-4.

## Evaluation

I compare the original and tuned replies on the same held-out conversations, including assistant turns in multi-turn cases. Earlier turns are provided from the reference conversation, not generated history. I inspect warmth, empathy when appropriate, helpfulness, naturalness, professionalism and unsupported promises. Response length is descriptive, not a quality score.

## Historical training result

I completed the original 390-conversation run in 3m 06s (117 optimizer steps). The best measured validation loss was 1.345791 at step 80, and the final validation loss was 1.437141. The subsequent rise suggests overfitting. I have not yet established an improvement in hospitality from the new configuration. See [reported training metrics](results/experiment_001_reported.json).

## Reproduce and publish

Open [`finetune.ipynb`](finetune.ipynb) in Google Colab using a GPU runtime and upload the portfolio ZIP when prompted. I publish the selected adapter only after evaluating its responses. The notebook generates the final README, model card, loss chart and paired predictions using the actual run.

**Status:** The historical training run is complete; the revised experiment and publication are not verified.

## Published Model

I published my fine-tuned Qwen3-4B LoRA adapters
on Hugging Face for reproducibility and reuse.

[View the model on Hugging Face](https://huggingface.co/SaeedBasheir/Qwen3-4B-Pizza-Hospitality)