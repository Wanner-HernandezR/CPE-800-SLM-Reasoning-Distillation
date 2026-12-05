#!/usr/bin/env python3
"""Conservative K/A/R dataset builder. Never auto-approves semantic rewrites.

Preview by default. --write writes new files exclusively (no overwrite).
"""
import argparse
import hashlib
import json
import re
from decimal import Decimal
from fractions import Fraction
from collections import Counter
from pathlib import Path


def load_records(path, key=None):
    path = Path(path)
    if path.suffix == '.jsonl':
        with path.open(encoding='utf-8') as fh:
            return [json.loads(s) for s in fh if s.strip()]
    data = json.loads(path.read_text(encoding='utf-8'))
    return data[key] if key is not None else data


def indexed(records, label):
    result = {}
    for row in records:
        idx = int(row['dataset_index'])
        if idx in result:
            raise ValueError(f'{label}: duplicate dataset_index {idx}')
        result[idx] = row
    return result


def text_key(text):
    return ' '.join(text.split())


def math_symbols(text):
    # Necessary, not sufficient, condition for preserving mathematics.
    # Include signed numeric tokens, equation signs, and arithmetic operators.
    return re.findall(r'(?<![\w.])-?\d[\d,]*(?:\.\d+)?%?|[=+*/×÷−]', text)



def validated_arithmetic_verbalization(source, candidate):
    """Accept exactly one verified arithmetic verbalization.

    Mathematical values and all surrounding text must be
    preserved. This is not a general semantic verifier.
    """
    if not isinstance(source, str):
        return False

    if not isinstance(candidate, str):
        return False

    number = (
        r"\$?(?:\d{1,3}(?:,\d{3})+|\d+)"
        r"(?:\.\d+)?"
    )

    pattern = re.compile(
        rf"(?<![\w.,/%+\-*/×÷=])"
        rf"(?P<a>{number})\s*"
        rf"(?P<op>[+\-*/])\s*"
        rf"(?P<b>{number})\s*=\s*"
        rf"(?P<c>{number})"
        rf"(?![\w.,/%+\-*/×÷=])"
    )

    matches = list(pattern.finditer(source))

    if len(matches) != 1:
        return False

    match = matches[0]

    words = {
        "+": "plus",
        "-": "minus",
        "*": "multiplied by",
        "/": "divided by",
    }

    operator = match.group("op")

    def value(text):
        return Fraction(
            Decimal(
                text.replace("$", "").replace(",", "")
            )
        )

    try:
        a = value(match.group("a"))
        b = value(match.group("b"))
        c = value(match.group("c"))

        if operator == "+":
            result = a + b
        elif operator == "-":
            result = a - b
        elif operator == "*":
            result = a * b
        elif operator == "/":
            if b == 0:
                return False
            result = a / b
        else:
            return False

    except (ValueError, ArithmeticError):
        return False

    if result != c:
        return False

    replacement = (
        match.group("a")
        + " "
        + words[operator]
        + " "
        + match.group("b")
        + " = "
        + match.group("c")
    )

    expected = (
        source[:match.start()]
        + replacement
        + source[match.end():]
    )

    return candidate == expected


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', default='data/processed/gsm8k_reference_cot_train1024.jsonl')
    ap.add_argument('--decisions', default='results/student_aware_decisions_train1024.json')
    ap.add_argument('--adapt-eval', default='results/student_aware_adaptation_nll_train1024_v4.json')
    ap.add_argument('--approvals', help='Optional JSON list of approved adaptation hashes')
    ap.add_argument('--remove-approvals', help='JSON list of reviewed REMOVE permissions')
    ap.add_argument('--output', default='data/processed/gsm8k_kar_train1024_v2.jsonl')
    ap.add_argument('--audit', default='results/kar_training_build_v2.json')
    ap.add_argument('--write', action='store_true', help='Write new files; never overwrite')
    args = ap.parse_args()

    train = load_records(args.train)
    decisions = indexed(load_records(args.decisions, 'results'), 'decisions')
    evaluations = load_records(args.adapt_eval, 'results')
    eval_by_step = {}

    for item in evaluations:
        key = (int(item['dataset_index']), int(item['step_index']))
        if key in eval_by_step:
            raise ValueError(f'duplicate adaptation evaluation {key}')
        eval_by_step[key] = item

    approvals = set()
    if args.approvals:
        for item in load_records(args.approvals):
            key = (
                int(item['dataset_index']),
                int(item['step_index']),
                item['adapted_sha256']
            )
            if key in approvals:
                raise ValueError(f'duplicate approval {key}')
            approvals.add(key)

    removal_approvals = {}
    if args.remove_approvals:
        for item in load_records(args.remove_approvals):
            key = (
                int(item['dataset_index']),
                int(item['step_index'])
            )
            if key in removal_approvals:
                raise ValueError(f'Duplicate REMOVE approval {key}')
            if not all(item.get(field) for field in (
                'original_sha256',
                'reasoning_sha256',
                'review_reason',
            )):
                raise ValueError(f'Incomplete REMOVE approval {key}')
            removal_approvals[key] = item

    if len(train) != 1024 or len(decisions) != 1024:
        raise ValueError(
            f'Expected 1024 examples, got {len(train)} training '
            f'and {len(decisions)} plans'
        )

    if {int(row['dataset_index']) for row in train} != set(decisions):
        raise ValueError('Training and planning datasets have different IDs')

    counts = Counter()
    log = []
    outputs = []
    used_approvals = set()
    used_removal_approvals = set()
    review_queue = []

    for row in train:
        idx = int(row['dataset_index'])
        plan = decisions[idx]

        if (
            row['question'] != plan['question']
            or str(row['final_answer']) != str(plan['final_answer'])
        ):
            raise ValueError(f'Question/answer mismatch at dataset_index {idx}')

        original = row['reasoning'].splitlines()
        planned = plan['decisions']

        if len(original) != len(planned) or not original:
            raise ValueError(f'Step segmentation mismatch at dataset_index {idx}')

        transformed = []
        decisions_log = []

        for position, (step, decision) in enumerate(
            zip(original, planned), start=1
        ):
            step_id = int(decision['step_index'])

            if step_id != position or step != decision['text']:
                raise ValueError(
                    f'Step alignment mismatch at {idx}, step {position}'
                )

            planned_action = decision['action']

            if planned_action not in {
                'KEEP', 'KEEP_REVIEW', 'ADAPT_CANDIDATE'
            }:
                raise ValueError(
                    f'Unexpected prior action {planned_action} at {idx}:{position}'
                )

            action = 'KEEP'
            text = step
            reason = 'preserve_by_default'

            if position == len(original):
                reason = 'protect_final_reasoning_step'

            elif (idx, position) in removal_approvals:
                approval = removal_approvals[(idx, position)]

                if digest(step) != approval['original_sha256']:
                    raise ValueError(
                        f'REMOVE source mismatch at {idx}:{position}'
                    )

                if digest(row['reasoning']) != approval['reasoning_sha256']:
                    raise ValueError(
                        f'REMOVE reasoning mismatch at {idx}:{position}'
                    )

                normalized = ' '.join(step.lower().split())

                if normalized != 'we change the writing of the equation:':
                    raise ValueError(
                        f'Unsupported removal at {idx}:{position}'
                    )

                action = 'REMOVE'
                text = ''
                reason = 'manually_verified_noncomputational_transition'
                used_removal_approvals.add((idx, position))
            elif any(
                text_key(step) == text_key(previous)
                for previous in transformed
            ):
                action = 'REMOVE'
                text = ''
                reason = 'exact_duplicate_of_retained_step'

            elif planned_action == 'ADAPT_CANDIDATE':
                evaluation = eval_by_step.get((idx, position))

                if evaluation:
                    candidate = evaluation.get('adapted')
                    source = evaluation.get('original')

                    improvement = (
                        isinstance(candidate, str)
                        and bool(candidate.strip())
                        and bool(evaluation.get('lower_nll'))
                        and float(evaluation['adapted_nll'])
                        < float(evaluation['original_nll_recomputed'])
                    )

                    structure = (
                        source == step
                        and isinstance(candidate, str)
                        and (
                            math_symbols(source)
                            == math_symbols(candidate)
                            or validated_arithmetic_verbalization(
                                source, candidate
                            )
                        )
                    )

                    approval = (
                        (idx, position, digest(candidate))
                        if isinstance(candidate, str)
                        else None
                    )

                    if improvement and structure:
                        counts['eligible_adaptations'] += 1

                        review_queue.append({
                            'dataset_index': idx,
                            'step_index': position,
                            'original': source,
                            'proposed': candidate,
                            'adapted_sha256': digest(candidate),
                            'original_nll': float(
                                evaluation['original_nll_recomputed']
                            ),
                            'adapted_nll': float(
                                evaluation['adapted_nll']
                            ),
                            'manually_approved': approval in approvals,
                        })

                        if approval in approvals:
                            action = 'ADAPT'
                            text = candidate
                            reason = (
                                'approved_nll_improvement_'
                                'and_math_tokens_match'
                            )
                            used_approvals.add(approval)
                        else:
                            reason = (
                                'eligible_adaptation_requires_manual_review'
                            )
                    else:
                        reason = (
                            'candidate_rejected_by_nll_or_structure_guard'
                        )
                else:
                    reason = 'no_evaluated_adaptation_available'

            if action != 'REMOVE':
                transformed.append(text)

            counts[action] += 1

            decisions_log.append({
                'step_index': position,
                'planned_action': planned_action,
                'applied_action': action,
                'reason': reason,
            })

        if not transformed or transformed[-1] != original[-1]:
            raise AssertionError(f'Final step was changed for {idx}')

        revised = dict(row)
        revised['reasoning'] = '\n'.join(transformed)
        revised['response'] = (
            revised['reasoning']
            + '\nFinal answer: '
            + str(row['final_answer'])
        )

        if (
            revised['final_answer'] != row['final_answer']
            or revised['question'] != row['question']
        ):
            raise AssertionError(f'Core fields changed for {idx}')

        outputs.append(revised)

        if any(
            d['applied_action'] != 'KEEP'
            for d in decisions_log
        ):
            log.append({
                'dataset_index': idx,
                'decisions': decisions_log,
            })

    if approvals != used_approvals:
        raise ValueError('Some approvals were unused/invalid; no files written')

    if set(removal_approvals) != used_removal_approvals:
        raise ValueError(
            'Some REMOVE approvals were unused or unsafe'
        )

    audit = {
        'experiment': 'kar_training_data_builder_v2',
        'input_train': args.train,
        'decision_source': args.decisions,
        'adapt_evaluation_source': args.adapt_eval,
        'removal_approval_source': args.remove_approvals,
        'examples': len(outputs),
        'step_action_counts': dict(sorted(counts.items())),
        'changed_examples': len(log),
        'changed_decisions': log,
        'adaptation_review_queue': review_queue,
        'safety_note': (
            'Exact duplicates can be removed; adaptations require '
            'explicit approval. Matching math tokens is not a semantic proof.'
        ),
    }

    print('Examples:', len(outputs))
    print('Applied actions:', {
        key: counts[key]
        for key in ['KEEP', 'ADAPT', 'REMOVE']
    })
    print(
        'Eligible adaptations awaiting approval:',
        counts['eligible_adaptations'] - counts['ADAPT']
    )
    print('Changed examples:', len(log))

    for entry in review_queue[:5]:
        print(
            '  Review candidate:',
            entry['dataset_index'],
            'step',
            entry['step_index'],
            'SHA256',
            entry['adapted_sha256'][:16]
        )

    if not args.write:
        print(
            'PREVIEW ONLY: no files modified. '
            'Re-run with --write after reviewing.'
        )
        return

    paths = [Path(args.output), Path(args.audit)]

    if (
        len(set(paths)) != len(paths)
        or any(path.exists() for path in paths)
    ):
        raise FileExistsError(
            'Refusing to overwrite an existing output/audit file'
        )

    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)

    with paths[0].open('x', encoding='utf-8') as fh:
        for record in outputs:
            fh.write(json.dumps(record, ensure_ascii=False) + '\n')

    with paths[1].open('x', encoding='utf-8') as fh:
        json.dump(audit, fh, indent=2, ensure_ascii=False)
        fh.write('\n')

    print('Saved new training data:', paths[0])
    print('Saved audit:', paths[1])


if __name__ == '__main__':
    main()
