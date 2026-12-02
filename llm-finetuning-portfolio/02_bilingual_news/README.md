# Bilingual News Summarization — English and Arabic

I designed this experiment to generate two short, factual summaries from a single news article: one in English and one in Arabic, each containing 40–45 words. It demonstrates multilingual generation, length control and faithful summarization.

## Data

I use an AI-assisted synthetic dataset of 48 fictional events, each represented by an English article and an Arabic article (96 examples). Both versions of a story stay in the same split, so translations cannot leak between training and testing. Every reference summary passes the 40–45 whitespace-delimited-word requirement in both languages. The articles are deliberately fictional and use repeated templates; this is a small controlled experiment, not a benchmark of real news.

## Approach

I use [unsloth/Qwen3-1.7B-bnb-4bit](https://huggingface.co/unsloth/Qwen3-1.7B-bnb-4bit) with 4-bit QLoRA, rank 8, alpha 16, assistant-only loss and validation-based checkpoint selection. The initial experiment configuration uses two epochs and a learning rate of 1e-4.

## Evaluation

I measure exact two-line format compliance, whether each summary is 40–45 words, and ROUGE-L F1 token overlap with the reference for each language. Format failures count as zero. These metrics do not establish factual accuracy or fluency; I inspect the paired outputs against the source article.

## Reproduce and publish

Open [`finetune.ipynb`](finetune.ipynb) in Google Colab using a GPU runtime and upload the portfolio ZIP when prompted. I publish the selected adapter only after evaluating its responses. The notebook generates the final README, model card, loss chart and paired predictions using the actual run.

**Status:** The dataset and notebook are prepared; GPU training and publication are not yet verified.
