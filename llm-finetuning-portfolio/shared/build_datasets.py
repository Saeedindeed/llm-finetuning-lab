from pathlib import Path
import json, random, collections, difflib, re, shutil
root=Path(__file__).resolve().parents[1]
random.seed(3407)
def write(p,records):
 p.parent.mkdir(parents=True,exist_ok=True); p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf8')
def record(system,user,answer,**kw): return {**kw,'messages':[{'role':'system','content':system},{'role':'user','content':user},{'role':'assistant','content':answer}]}
def split_by(records,key,counts):
 groups=collections.defaultdict(list)
 for r in records:groups[r[key]].append(r)
 out={k:[] for k in ('train','val','test')}
 rng=random.Random(3407)
 for g in sorted(groups):
  rr=groups[g]; rng.shuffle(rr); a,b=counts; out['train']+=rr[:a];out['val']+=rr[a:a+b];out['test']+=rr[a+b:]
 for rr in out.values():rng.shuffle(rr)
 return out
def save(project,records,splits):
 folder=root/project/'data';write(folder/'all.jsonl',records)
 for name,rr in splits.items():write(folder/f'{name}.jsonl',rr)
 print(project,len(records),{k:len(v) for k,v in splits.items()})
pizza=[json.loads(l) for l in (root/'01_pizza_palace/data/expansion_source.jsonl').read_text().splitlines()]
if not (root/'01_pizza_palace/data/train.jsonl').exists():
 save('01_pizza_palace',pizza,split_by(pizza,'category',(29,4)))
else:
 print('Preserving existing Pizza Palace splits.')
# News: both languages of an event stay in the same split.
sys='You are a bilingual news summarizer. Read the article and write two factual summaries, each 40–45 whitespace-delimited words, one in English and one in Arabic. Do not invent facts. Return exactly two lines starting English: and Arabic:.'
def wc(s):return len(s.split())
def select(candidates):
 valid=[s for s in candidates if 40<=wc(s)<=45]
 if not valid:raise ValueError([(wc(x),x) for x in candidates])
 return min(valid,key=lambda x:abs(wc(x)-42))
news=[]; events=collections.defaultdict(list)
for i,line in enumerate((root/'02_bilingual_news/data/synthetic_events.txt').read_text().splitlines(),1):
 cat,a,b,d,g,e,f,aa,bb,dd,gg,ee,ff=line.split('|')
 # Use distinct phrase order and preserve all stated facts. The source explicitly says no further details.
 en_core=[f'{a} announced {b} on {d} to {g}. The announcement said {e}, and confirmed that {f}.',f'On {d}, {a} announced {b}, aiming to {g}. The plans state that {e}. The announcement also confirmed that {f}.',f'{a} announced {b} on {d}. The initiative aims to {g}. The announcement specifies that {e} and that {f}.']
 ar_core=[f'صدر يوم {dd} بيان عن {aa} بشأن {bb} بهدف {gg}. وأوضح البيان أن {ee}، وأشار إلى أن {ff}.',f'أعلن بيان صادر عن {aa} يوم {dd} عن {bb} في إطار جهود تهدف إلى {gg}. وذكر البيان أن {ee}، وأن {ff}.',f'كشف بيان يوم {dd} عن {bb} من جانب {aa} بهدف {gg}. وأفاد البيان بأن {ee}، موضحا أن {ff}.']
 en_ends=['',' No further details were released.',' No additional implementation details were released.',' The statement provided no further implementation details.',' No further details about the implementation were made public.',' The statement did not provide any further details about the implementation.',' The announcement did not provide any additional details about how the initiative will be implemented.']
 ar_ends=['',' ولم ينشر البيان تفاصيل أخرى.',' ولم يذكر البيان تفاصيل إضافية عن التنفيذ.',' ولم يتضمن البيان أي تفاصيل إضافية عن آلية التنفيذ.',' ولم يوضح البيان حتى الآن أي تفاصيل إضافية تتعلق بطريقة التنفيذ.',' ولم يتضمن البيان الصادر عن الجهة أي تفاصيل إضافية تتعلق بآلية تنفيذ هذه المبادرة.']
 en=select([x+y for x in en_core for y in en_ends]); ar=select([x+y for x in ar_core for y in ar_ends])
 # Longer source with reordered facts, not a real report. Repeated generic context intentionally limited.
 en_sources=[f'A statement issued on {d} outlined plans for {b}. The organisation behind the proposal is {a.lower().removeprefix("the ")}. The stated purpose is to {g}.\n\nThe statement also sets out practical information: {e}. It confirms that {f}. These are the details made available in the announcement; no further implementation information was released.',f'{a} issued a statement on {d}. The document says that {e} and that {f}. Both details concern {b}, which the organisation says is intended to {g}.\n\nThe announcement describes the proposed action and its purpose but does not provide additional implementation details.',f'The planned measure is {b}. It was announced on {d} by {a.lower().removeprefix("the ")}. Its stated purpose is to {g}.\n\nAccording to the statement, {e}. A further point in the announcement is that {f}. No other details about implementation were made public.']
 ar_sources=[f'تضمن بيان صدر يوم {dd} معلومات عن {bb}. وصدر البيان عن {aa}، وذكر أن الهدف من هذه الخطوة هو {gg}.\n\nوفيما يتعلق بالتفاصيل العملية، أشار البيان إلى أن {ee}، كما أكد أن {ff}. ولم تنشر الجهة معلومات إضافية عن آلية التنفيذ.',f'أوضح بيان عن {aa} صدر يوم {dd} أن {ee}، وأن {ff}. وتتعلق هذه المعلومات بإعلان عن {bb}.\n\nوأشار البيان إلى أن الغاية من المبادرة هي {gg}. ولم يتضمن البيان تفاصيل أخرى عن طريقة التنفيذ.',f'تتعلق الخطوة المعلنة يوم {dd} من جانب {aa} بموضوع {bb}. وتهدف هذه الخطوة، وفق البيان، إلى {gg}.\n\nوذكر البيان أن {ee}، وأشار كذلك إلى أن {ff}. ولم تتوفر معلومات أخرى عن تفاصيل التنفيذ.']
 for lang,article in [('en',en_sources[i%3]),('ar',ar_sources[(i+1)%3])]:
  r=record(sys,('Article (fictional):\n' if lang=='en' else 'مقال خيالي:\n')+article,f'English: {en}\nArabic: {ar}',event_id=f'NEWS-{i:03}',category=cat,source_language=lang,english_words=wc(en),arabic_words=wc(ar)); news.append(r);events[cat].append(r)
ns={k:[] for k in ('train','val','test')};rng=random.Random(3407)
for cat,rr in sorted(events.items()):
 ids=sorted({r['event_id'] for r in rr});rng.shuffle(ids)
 for key,subset in [('train',ids[:6]),('val',ids[6:7]),('test',ids[7:])]:ns[key].extend(r for r in rr if r['event_id'] in subset)
for rr in ns.values():rng.shuffle(rr)
save('02_bilingual_news',news,ns)
# Commit diffs are illustrative excerpts, not executable complete source files.
sys='You write concise Git commit messages from a ticket ID and a unified diff. Return exactly: <ticket ID>: <imperative description> followed by a blank line and Category: <feature|defect|poc>. Preserve the supplied ticket ID. Choose the category from the change; do not invent details.'
commits=[]
for i,line in enumerate((root/'03_git_commit_generator/data/synthetic_changes.txt').read_text().splitlines(),1):
 cat,path,old,new,desc=line.split('|');old=old.replace('\\n','\n');new=new.replace('\\n','\n')
 # Correct a reference that claims configurability when the diff only sets a fixed timeout.
 if path=='client.py':desc='Set a five-second timeout on HTTP requests'
 ticket=f'{"JIRA" if i%2 else "REQ"}-{1000+i*17}'
 diff='\n'.join(difflib.unified_diff(old.splitlines(),new.splitlines(),fromfile='a/'+path,tofile='b/'+path,lineterm=''))
 instruction=['Write the commit message.','Generate a commit message for this change.','Summarize this patch in the required commit format.'][i%3]
 commits.append(record(sys,f'{instruction}\nTicket: {ticket}\nDiff:\n{diff}',f'{ticket}: {desc}\n\nCategory: {cat}',case_id=f'COMMIT-{i:03}',category=cat,ticket=ticket))
save('03_git_commit_generator',commits,split_by(commits,'category',(24,3)))
# Data manifests and strict split checks.
for proj in ['01_pizza_palace','02_bilingual_news','03_git_commit_generator']:
 d=root/proj/'data'; splits={k:[json.loads(l) for l in (d/f'{k}.jsonl').read_text().splitlines()] for k in ('train','val','test')}; keys={k:{json.dumps(r['messages'],ensure_ascii=False,sort_keys=True) for r in rr} for k,rr in splits.items()};assert all(len(keys[k])==len(splits[k]) for k in splits);assert not(keys['train']&keys['val'] or keys['train']&keys['test'] or keys['val']&keys['test']);
 if proj=='02_bilingual_news':
  eids={k:{r['event_id'] for r in rr} for k,rr in splits.items()}; assert not(eids['train']&eids['val'] or eids['train']&eids['test'] or eids['val']&eids['test']); assert all(40<=r['english_words']<=45 and 40<=r['arabic_words']<=45 for r in news)
 (d/'manifest.json').write_text(json.dumps({'counts':{k:len(v) for k,v in splits.items()},'categories':{k:dict(collections.Counter(r['category'] for r in v)) for k,v in splits.items()},'seed':3407,'synthetic':True,'note':'Fallback expansion-only split; not the historical 390-record split.' if proj.startswith('01') else 'New synthetic dataset; not a real-world benchmark.'},indent=2))
