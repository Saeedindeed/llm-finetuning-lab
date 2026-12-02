"""Produce a first-person model card from measured experiment data."""
from pathlib import Path


def make_readme(title, objective, limitations, base_id, config, training, metrics, comparisons):
    count = config['dataset_counts']
    best = training.get('best_metric')
    best_text = f'{best:.6f}' if isinstance(best, (float, int)) else 'Not recorded'
    checkpoint = training.get('best_checkpoint')
    checkpoint = Path(checkpoint).name if checkpoint else 'Not recorded'
    runtime = training.get('training_metrics', {}).get('train_runtime')
    duration = f'{runtime:.1f} seconds' if isinstance(runtime, (float, int)) else 'Not recorded'
    rows = ['| Metric | Base | Fine-tuned |', '|---|---:|---:|']
    for key, value in metrics['baseline'].items():
        tuned = metrics['finetuned'][key]
        rows.append(f'| {key.replace("_", " ")} | {value:.3f} | {tuned:.3f} |')
    examples = []
    for i,item in enumerate(comparisons[:3],1):
        examples.append(f'### Held-out example {i}')
        for label, value in [('Input',item['messages'][-1]['content']),('Base model',item['baseline']),('Fine-tuned',item['finetuned']),('Reference',item['reference'])]:
            examples.append(f'**{label}:**\n\n' + '\n'.join('> '+line for line in value.splitlines()))
    config_text = f"{config['epochs']} epochs, learning rate {config['learning_rate']}, rank {config['rank']}, alpha {config['alpha']}, context {config['max_length']}"
    if config.get('reused_previous_adapter'):
        config_text += ' (reused historical selected checkpoint)'
    return f'''---
library_name: peft
base_model: {base_id}
pipeline_tag: text-generation
tags:
- qlora
- unsloth
- supervised-fine-tuning
---
# {title}

{objective}

## My approach

I used an AI-assisted synthetic dataset and supervised fine-tuning with 4-bit QLoRA and assistant-only loss. I selected a checkpoint based on validation loss, then generated responses on the held-out test split using the same decoding settings as the base model. I did not update the frozen base weights.

| Setting | Value |
|---|---|
| Base model | [{base_id}](https://huggingface.co/{base_id}) |
| Train / validation / test | {count[0]} / {count[1]} / {count[2]} |
| Configuration | {config_text} |
| Optimizer steps | {training.get('global_step', 'Not recorded')} |
| Training runtime | {duration} |
| Best validation loss | {best_text} |
| Selected checkpoint | {checkpoint} |

## Held-out evaluation

The following results are calculated from the generated outputs. Rates and overlap metrics use a 0–1 scale. A lower loss or higher overlap is not sufficient evidence of factual accuracy or suitability for deployment.

{chr(10).join(rows)}

## Before and after

I report the first three held-out assistant turns in their fixed order, not hand-picked successes. Full comparisons are saved in `results/comparisons.jsonl` in the accompanying project repository.

{chr(10).join(examples)}

## How to use the adapter

This repository contains LoRA adapter weights, not a standalone merged model. The original base model is required. For example, with Unsloth installed and a supported GPU:

```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="<published Hugging Face adapter repository>",
    max_seq_length={config['load_length']},
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)
messages = {comparisons[0]['messages']!r}
inputs = tokenizer.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_dict=True, return_tensors="pt", **{config['template']!r}
).to(model.get_input_embeddings().weight.device)
output = model.generate(**inputs, max_new_tokens={config['max_new_tokens']}, do_sample=False)
print(tokenizer.decode(output[0, inputs['input_ids'].shape[-1]:], skip_special_tokens=True))
```

## Limitations

{limitations}

This is a portfolio experiment, not a production-ready model. I do not claim measured improvements beyond the recorded results.
'''
