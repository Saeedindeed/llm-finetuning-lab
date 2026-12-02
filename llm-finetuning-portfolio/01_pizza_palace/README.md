# Pizza Palace — Behavioral Fine-Tuning of Qwen3-4B

[Published LoRA adapter](https://huggingface.co/SaeedBasheir/Qwen3-4B-Pizza-Hospitality) · [Training notebook](finetune.ipynb) · [Dataset](data/) · [Portfolio](../../README.md)

## Objective

I wanted to adapt a general-purpose language model into a warm, empathetic restaurant assistant without memorizing menu facts or inventing prices, products or compensation.

## My experiments

I used 4-bit QLoRA, rank 8, alpha 16, assistant-only loss masking and validation-based checkpoint selection. My datasets contain AI-assisted synthetic conversations across ten behavioral categories.

| Setting | Original run | Follow-up run |
|---|---:|---:|
| Conversations | 390 | 370 |
| Train / validation / test | 310 / 40 / 40 | 290 / 40 / 40 |
| Epochs | 3 | 2 |
| Learning rate | 2e-4 | 1e-4 |
| Optimizer steps | 117 | 74 |
| Runtime | 186 s | 146.7 s |
| Best validation loss | 1.345791 | 1.564539 |
| Best step | 80 | 74 |

![Original experiment loss curve](../../assets/pizza-training-loss.svg)

I observed rising validation loss after step 80 in the original run. In the follow-up run, measured validation loss fell from 2.582706 at step 10 to 1.564539 at step 74. The follow-up used the recovered 370-record dataset; these are different splits, so I cannot compare absolute validation losses as if they came from the same experiment.

## Held-out evaluation — follow-up run

| Metric | Base | Fine-tuned |
|---|---:|---:|
| Assistant turns | 44 | 44 |
| Mean response words | 56.59 | 13.27 |

The model generated responses that were 76.5% shorter on average. This demonstrates concision, not necessarily improved customer-service quality. I used identical held-out inputs and decoding settings. Multi-turn evaluation uses reference history rather than generated history.

### Actual before-and-after responses

These are the first two held-out examples in their original order, taken from my exported evaluation.

**Customer:** The celebration went really well.

**Base:** That's great to hear! I'm so glad the celebration went well. It was a pleasure being part of the event. If you need anything else, feel free to ask! 🍕🎉

**Fine-tuned:** I'm glad the celebration was a success. What was the highlight?

**Customer:** The bag leaked all over my car seat.

**Base:** I'm sorry to hear that! I'm here to help. Could you please tell me:

1. What type of bag you used (e.g., plastic, paper, etc.)?
2. How long the bag was in your car?
3. Did you try to clean it up immediately?

I'll do my best to assist you with the next steps.

**Fine-tuned:** I'm sorry that happened. I hope you can wash it out before it dries.

**What I learned:** The second response loses an opportunity to address the complaint. My next priority would be better examples and evaluation of helpfulness, rather than shorter replies alone.

## Reproduce and reuse

The follow-up used `unsloth/Qwen3-4B-unsloth-bnb-4bit`, a context limit of 256, two epochs and the 290/40/40 split. Open the notebook on a compatible GPU and use the packaged dataset. See [historical training metrics](results/experiment_001_reported.json).

The Hugging Face repository contains the published adapter according to my export record. The adapter requires its original base model; it is not a standalone merged model. Remote weights have not been independently verified.

This is a small controlled learning experiment, not a production restaurant assistant.
