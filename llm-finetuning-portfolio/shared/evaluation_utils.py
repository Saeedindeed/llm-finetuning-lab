"""Shared generation and task metrics for the three portfolio experiments."""
import json
import re
from pathlib import Path
from statistics import mean


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


def save_jsonl(records, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in records), encoding='utf-8')


def targets(records):
    for i, row in enumerate(records, 1):
        for j, msg in enumerate(row['messages']):
            if msg['role'] == 'assistant':
                yield dict(record_id=i, turn_id=j, category=row.get('category', ''),
                           messages=row['messages'][:j], reference=msg['content'],
                           **{k: row[k] for k in ('ticket', 'event_id', 'source_language') if k in row})


def predict(model, tokenizer, messages, template_kwargs, max_new_tokens=256):
    import torch
    inputs = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                           return_dict=True, return_tensors='pt', **template_kwargs)
    device = model.get_input_embeddings().weight.device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(output[0, inputs['input_ids'].shape[-1]:], skip_special_tokens=True).strip()


def evaluate(model, tokenizer, records, template_kwargs, path, max_new_tokens=256):
    from unsloth import FastLanguageModel
    from tqdm.auto import tqdm
    FastLanguageModel.for_inference(model)
    model.eval()
    rows = list(targets(records))
    for row in tqdm(rows, desc='Held-out generation'):
        row['prediction'] = predict(model, tokenizer, row['messages'], template_kwargs, max_new_tokens)
    save_jsonl(rows, path)
    return rows


def pair_results(base, tuned):
    assert len(base) == len(tuned)
    pairs = []
    for a, b in zip(base, tuned):
        for key in ('record_id', 'turn_id', 'messages', 'reference'):
            assert a[key] == b[key], f'Mismatched evaluation: {key}'
        pairs.append({**{k:v for k,v in a.items() if k != 'prediction'},
                      'baseline': a['prediction'], 'finetuned': b['prediction']})
    return pairs


def lcs_f1(pred, ref):
    # Whitespace/punctuation-token overlap; intentionally not a factuality metric.
    a, b = re.findall(r'\w+', pred.lower()), re.findall(r'\w+', ref.lower())
    if not a or not b:
        return 0.0
    dp = [0] * (len(b)+1)
    for x in a:
        prev = 0
        for j,y in enumerate(b, 1):
            old = dp[j]
            dp[j] = prev+1 if x == y else max(dp[j], dp[j-1])
            prev = old
    return 2*dp[-1]/(len(a)+len(b))


def parse_news(text):
    m = re.fullmatch(r'English:[ \t]*(\S[^\n]*)\nArabic:[ \t]*(\S[^\n]*)', text.strip())
    return m.groups() if m else None


def parse_commit(text):
    return re.fullmatch(r'((?:JIRA|REQ)-\d+): ([^\n]+)\n\nCategory: (feature|defect|poc)', text.strip())


def task_metrics(rows, task):
    n = len(rows)
    assert n
    if task == 'pizza':
        # Descriptive only: hospitality and truthfulness require human inspection.
        return {'assistant_turns': n, 'mean_response_words': round(mean(len(r['prediction'].split()) for r in rows), 2)}
    if task == 'news':
        parsed = [parse_news(r['prediction']) for r in rows]
        refs = [parse_news(r['reference']) for r in rows]
        return {'examples': n,
                'format_rate': mean(p is not None for p in parsed),
                'english_40_45_rate': mean(bool(p and 40 <= len(p[0].split()) <= 45) for p in parsed),
                'arabic_40_45_rate': mean(bool(p and 40 <= len(p[1].split()) <= 45) for p in parsed),
                'both_lengths_rate': mean(bool(p and all(40 <= len(s.split()) <= 45 for s in p)) for p in parsed),
                'english_rouge_l_f1': mean(lcs_f1(p[0],r[0]) if p else 0 for p,r in zip(parsed,refs)),
                'arabic_rouge_l_f1': mean(lcs_f1(p[1],r[1]) if p else 0 for p,r in zip(parsed,refs))}
    parsed = [parse_commit(r['prediction']) for r in rows]
    refs = [parse_commit(r['reference']) for r in rows]
    return {'examples': n, 'format_rate': mean(p is not None for p in parsed),
            'ticket_accuracy': mean(bool(p and p[1] == r[1]) for p,r in zip(parsed,refs)),
            'category_accuracy': mean(bool(p and p[3] == r[3]) for p,r in zip(parsed,refs)),
            'description_rouge_l_f1': mean(lcs_f1(p[2],r[2]) if p else 0 for p,r in zip(parsed,refs)),
            'exact_match_rate': mean(r['prediction'].strip() == r['reference'].strip() for r in rows)}
