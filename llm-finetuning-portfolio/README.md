# LLM Fine-Tuning Portfolio

I built this collection to explore how parameter-efficient fine-tuning can adapt language models for three different tasks: customer-service behavior, bilingual summarization, and structured developer tooling. I use Python, QLoRA, Unsloth, PEFT and Hugging Face TRL on a Google Colab GPU. Each project includes independent AI-assisted synthetic data, a reproducible notebook and held-out evaluation.

| Project | Model | Dataset | Evaluation |
|---|---|---|---|
| [Pizza Palace](01_pizza_palace/) | Qwen3-4B | 390 original; 370-record fallback | Paired hospitality responses and validation loss |
| [Bilingual news](02_bilingual_news/) | Qwen3-1.7B | 96 articles / 48 events | Word-count compliance, format, English and Arabic token overlap |
| [Git commit generator](03_git_commit_generator/) | Qwen2.5-Coder-1.5B-Instruct | 90 ticket/diff examples | Ticket and category accuracy, format, description overlap |

## My workflow

Original synthetic data → train/validation/test split → 4-bit base model → LoRA adapters → assistant-only supervised fine-tuning → best validation checkpoint → held-out evaluation → Hugging Face publication.

I kept the training code visible in each notebook and shared the evaluation and model-card functions. I compare identical held-out inputs against both the base model and the selected adapter, and I report limitations rather than imply that a lower loss guarantees improved responses.

## Reproduce

1. Download or create `llm-finetuning-portfolio.zip` containing the top-level `llm-finetuning-portfolio/` directory. Open one project notebook in Colab, select a T4 GPU and run its cells in order. Upload the archive when prompted. Use a fresh GPU runtime for the next project.
2. For Pizza Palace, I prefer the original 310/40/40 split from my existing local lab. The packaged 290/40/40 split is a fallback constructed only from the recovered 370 expansion records. I do not evaluate the old adapter on this changed split. Keep the original lab separately; if available, copy its exact `train.jsonl`, `val.jsonl`, and `test.jsonl` over the fallback files before zipping, or retain the original lab archive in Colab.
3. Inspect the generated comparison. Enter `y` in the publishing cell to upload the selected adapter and model card using a Hugging Face write token. Otherwise the adapter stays on Drive. No large model exports are required.
4. Download the results ZIP and extract it into the corresponding project directory. Download the executed notebook separately and replace `finetune.ipynb`. Commit the updated README, notebook, exact split files and results to GitHub, not model weights or tokens.

## Current experiment status

All three projects have completed training and held-out evaluation. I also ran an earlier Pizza Palace experiment on the original 390-conversation dataset. My follow-up Pizza experiment reduced mean response length from 56.59 to 13.27 words (44 assistant turns), but did not establish improved hospitality. Bilingual output format compliance improved from 1/12 to 12/12; Git commit format compliance improved from 1/9 to 9/9. See the [portfolio landing page](../README.md) and individual READMEs for actual results, model links and limitations.

## Technical notes

- The data is fictional and AI-assisted. The included datasets are small and template-driven; results do not establish production readiness.
- The dataset generators are in `shared/build_datasets.py`; the synthetic source material is in each data directory. Running the generator overwrites the generated news and commit splits; it preserves existing Pizza splits.
- `shared/evaluation_utils.py` implements deterministic generation and task metrics. `shared/portfolio_utils.py` constructs model cards from actual measured results.
- No instructor repository or private source is required to reproduce this package.
