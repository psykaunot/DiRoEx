"""Archived answers and paired scoring shared by RQ1 and RQ2."""
import csv
import json
import math
import re
from collections import defaultdict

VARIANTS = ('original', 'injected')
TEACHER_PREFIX = re.compile(r"^\s*(?:ANSWER:\s*)+", re.I)


def prompts(path):
    pairs = defaultdict(dict)
    ids = set()
    with path.open() as stream:
        for row in map(json.loads, stream):
            if row['kind'] != 'failure_inserted' or row['condition'] != 'steps_only':
                continue
            trial, variant, key = row['trial'], row['variant'], row['id']
            if key in ids or variant not in VARIANTS or variant in pairs[trial]:
                raise ValueError(f'Invalid prompt: {key}')
            if row['truth']['failures'] is not (variant == 'injected'):
                raise ValueError(f'Unexpected ground truth: {key}')
            ids.add(key)
            pairs[trial][variant] = key
    if len(pairs) != 149 or len(ids) != 298:
        raise ValueError('Expected 149 complete insertion pairs')
    return pairs, ids


def answers(path, ids):
    texts = {}
    with path.open() as stream:
        for row in map(json.loads, stream):
            key = row['id']
            if key in ids:
                if key in texts:
                    raise ValueError(f'Duplicate answer: {key}')
                texts[key] = row['answer']
    if texts.keys() != ids:
        raise ValueError(f'Incomplete answers: {path}')
    return texts


def references(path, keys):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    table = {tuple(row[k] for k in keys): row for row in rows}
    if len(table) != len(rows):
        raise ValueError(f'Duplicate reference: {path}')
    return table


def pair_outcomes(negative, positive):
    return dict(original_verdict=negative, injected_verdict=positive,
                detection=positive == 'yes', false_alarm=negative == 'yes',
                correct_negative=negative == 'no',
                correct_pair=negative == 'no' and positive == 'yes',
                unclear_original=negative == 'unclear', unclear_injected=positive == 'unclear')


def mcnemar(gains, losses):
    n = gains + losses
    tail = sum(math.comb(n, k) for k in range(min(gains, losses) + 1))
    return min(1, 2 * tail / (2 ** n))


def holm(tests):
    adjusted = 0
    for i, row in enumerate(sorted(tests, key=lambda r: r['p'])):
        adjusted = max(adjusted, min(1, (len(tests) - i) * row['p']))
        row.update(holm=adjusted, significant=str(adjusted <= .05).lower())
