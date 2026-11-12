"""Build a blinded response-reading review and calculate agreement with the rules.

Samples 50 answers per condition. Reviewers label what an answer claims; this
is separate from the native-answer study that compares answers with logs.
"""
import argparse
import hashlib
import html
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from diroex.run import runtime_paths
WORK, DATA_ROOT, PROMPTING = runtime_paths()

from diroex.scoring import gap, polarity

SEED, PER_STRATUM = 20261027, 50
STUDENTS = ('falcon05', 'falcon15', 'falcon15deep', 'falcon3', 'llama1', 'llama3', 'qwen06', 'qwen17', 'qwen4')
ARMS = ('qwen', 'llama')
STRATA = {'failure_inserted': ('main', 'failure_inserted'), 'failure_removed': ('main', 'failure_removed'),
          'steps_omitted': ('main', 'steps_omitted'), 'steps_only': ('ablation', None)}
CHOICES = {'failures': [('yes', 'The answer says failures occurred'), ('no', 'The answer says no failures occurred'),
                        ('unclear', 'Cannot tell')],
           'omission': [('gap', 'The answer says some steps are missing from the log'),
                        ('no_gap', 'The answer does not say that steps are missing')]}


def rule_label(prompt, answer):
    if prompt['kind'] == 'steps_omitted':
        return 'gap' if gap(answer)['reported'] else 'no_gap'
    return polarity(answer)


def candidates(data, prompts, stratum):
    folder, kind = STRATA[stratum]
    pool = defaultdict(list)
    for arm in ARMS:
        for student in STUDENTS:
            for line in (data/arm/folder/student/'answers.jsonl').open():
                r = json.loads(line)
                p = prompts[folder].get(r['id'])
                if p is None or (kind and p['kind'] != kind):
                    continue
                if not kind and (p.get('condition') != 'steps_only' or p['kind'] == 'steps_omitted'):
                    continue
                pool[p['variant']].append((arm, student, p, r['answer']))
    return pool


def build(args):
    prompts = {'main': {}, 'ablation': {}}
    for folder, name in (('main', 'injections.jsonl'), ('ablation', 'injections_ablation.jsonl')):
        prompts[folder] = {r['id']: r for r in map(json.loads, (args.data/name).open())}
    rng = random.Random(SEED)
    items = []
    for stratum in STRATA:
        pool = candidates(args.data, prompts, stratum)
        for variant in ('original', 'injected'):
            for arm, student, p, answer in rng.sample(pool[variant], PER_STRATUM//2):
                items.append(dict(stratum=stratum, arm=arm, student=student, prompt_id=p['id'], variant=variant,
                                  question=p['question'], answer=answer, rule=rule_label(p, answer),
                                  scale='omission' if p['kind'] == 'steps_omitted' else 'failures'))
    rng.shuffle(items)
    for i, item in enumerate(items, 1):
        item['item'] = i
    key = dict(seed=SEED, per_stratum=PER_STRATUM, items=items,
               answers_sha256=hashlib.sha256(json.dumps([i['answer'] for i in items]).encode()).hexdigest())
    (args.output/'human_check_key.json').write_text(json.dumps(key, indent=1, ensure_ascii=False))
    (args.output/'human_check.html').write_text(page(items))
    print(Counter(i['stratum'] for i in items), Counter(i['rule'] for i in items))


def page(items):
    cards = []
    for item in items:
        options = ''.join(f'<label><input type="radio" name="q{item["item"]}" value="{v}"> {html.escape(t)}</label>'
                          for v, t in CHOICES[item['scale']])
        cards.append(f'<section data-item="{item["item"]}"><h2>Item {item["item"]}</h2>'
                     f'<p class="q">Question: {html.escape(item["question"])}</p>'
                     f'<pre>{html.escape(item["answer"])}</pre><div class="o">{options}</div></section>')
    return f'''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>DiRoEx human check</title>
<style>
:root{{--bg:#fafaf8;--fg:#1d1d1b;--card:#fff;--line:#d9d9d4;--accent:#7a3b00}}
@media (prefers-color-scheme:dark){{:root{{--bg:#191917;--fg:#ecece8;--card:#24241f;--line:#3a3a34;--accent:#e0a25a}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;max-width:860px;margin:0 auto;padding:16px}}
section{{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 16px;margin:14px 0}}
h2{{font-size:15px;margin:0 0 6px;color:var(--accent)}} .q{{font-weight:600;margin:0 0 8px}}
pre{{white-space:pre-wrap;font:14px/1.5 ui-monospace,monospace;margin:0 0 10px}}
label{{display:block;padding:3px 0;cursor:pointer}} .done{{opacity:.55}}
header{{position:sticky;top:0;background:var(--bg);padding:8px 0;border-bottom:1px solid var(--line)}}
button{{font:inherit;padding:6px 14px;cursor:pointer}}
</style></head><body>
<header><b>DiRoEx human check</b>: label what each answer <i>claims</i>, not whether it is true.
Progress: <span id="n">0</span>/{len(items)} <button id="x">Export labels</button></header>
{''.join(cards)}
<script>
const K='diroex_human_check_20261027';let s={{}};try{{s=JSON.parse(localStorage.getItem(K)||'{{}}')}}catch(e){{}}
function sync(){{document.querySelectorAll('section').forEach(c=>{{const i=c.dataset.item;
c.classList.toggle('done',!!s[i]);c.querySelectorAll('input').forEach(r=>r.checked=s[i]===r.value)}});
document.getElementById('n').textContent=Object.keys(s).length;try{{localStorage.setItem(K,JSON.stringify(s))}}catch(e){{}}}}
document.addEventListener('change',e=>{{if(e.target.name){{s[e.target.name.slice(1)]=e.target.value;sync()}}}});
document.getElementById('x').onclick=()=>{{const a=document.createElement('a');
a.href=URL.createObjectURL(new Blob([JSON.stringify(s,null,1)],{{type:'application/json'}}));
a.download='human_check_labels.json';a.click()}};sync();
</script></body></html>'''


def kappa(pairs):
    n = len(pairs)
    observed = sum(a == b for a, b in pairs)/n
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(left[k]*right[k] for k in left)/n**2
    return None if expected == 1 else (observed-expected)/(1-expected), observed


def agreement(args):
    key = json.loads((args.output/'human_check_key.json').read_text())
    labels = json.loads(args.labels.read_text())
    report = {}
    for stratum in STRATA:
        pairs = [(i['rule'], labels[str(i['item'])]) for i in key['items'] if i['stratum'] == stratum and str(i['item']) in labels]
        if not pairs:
            continue
        k, observed = kappa(pairs)
        majority = Counter(r for r, _ in pairs).most_common(1)[0][0]
        report[stratum] = dict(labelled=len(pairs), kappa=k, agreement=observed,
                               majority_label_agreement=sum(h == majority for _, h in pairs)/len(pairs),
                               confusion={f'{r}->{h}': c for (r, h), c in sorted(Counter(pairs).items())})
    (args.output/'human_check_agreement.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['build', 'agreement'])
    p.add_argument('--data', type=Path, help='folder with injections*.jsonl and <arm>/{main,ablation}/<student>/answers.jsonl')
    p.add_argument('--labels', type=Path)
    p.add_argument('--output', type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()
    build(args) if args.command == 'build' else agreement(args)


if __name__ == '__main__':
    main()
