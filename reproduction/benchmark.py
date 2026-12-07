"""Forge's transparent scoring policy, inspired by the supplied workbook.

Not the official implementation of AutoReproduce, RECLAIM, or Artisan.
"""
import json
import math
from pathlib import Path


def usage(transcript):
    turns, counters, models = 0, {}, set()
    path = Path(transcript)
    if not path.exists():
        return {'turns': None, 'tokens': None, 'models': [], 'usd': None}
    with path.open() as stream:
        for line in stream:
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if event.get('model'):
                models.add(event['model'])
            if event.get('type') == 'turn.completed':
                turns += 1
                for key, value in (event.get('usage') or {}).items():
                    if isinstance(value, (int, float)):
                        counters[key] = counters.get(key, 0) + value
    return {'turns': turns, 'tokens': counters or None, 'models': sorted(models), 'usd': None,
            'usd_note': 'Subscription cost is not inferred from token counts.'}


def relative_gap(candidate, reference):
    if reference == 0:
        return 0.0 if candidate == 0 else None
    return (candidate - reference) / abs(reference)


def average_runs(runs, seeds, protocol_sha256):
    """Average metrics, never predictions; reject missing or incompatible repetitions."""
    if (len(seeds) != 3 or len(set(seeds)) != 3 or
            [run['seed'] for run in runs] != seeds):
        raise ValueError('Expected all three seeds exactly once, in protocol order')
    first = runs[0]['metrics']
    models = [row['model'] for row in first['results']]
    if not models or len(set(models)) != len(models):
        raise ValueError('Invalid seed-run model coverage')
    for run in runs:
        metrics = run['metrics']
        if not metrics.get('replay_verified'):
            raise ValueError('Every seed requires independent inference replay')
        for field in ('dataset_sha256', 'prediction_shape', 'test_target_start_rows', 'mean', 'scale', 'units'):
            if metrics.get(field) != first.get(field):
                raise ValueError('Seed runs have different ' + field)
        if [row['model'] for row in metrics['results']] != models:
            raise ValueError('Seed runs have different model coverage')
        for row in metrics['results']:
            for metric in ('mse', 'mae'):
                value = row[metric]
                if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                    raise ValueError('Invalid seed-run metric')
    result = {key: value for key, value in first.items() if key != 'results'}
    result.update(protocol_sha256=protocol_sha256, aggregation='arithmetic_mean',
                  seeds=list(seeds), run_count=3, per_seed=runs, results=[])
    for index, model in enumerate(models):
        row = {'model': model}
        for metric in ('mse', 'mae'):
            row[metric] = math.fsum(run['metrics']['results'][index][metric] / 3 for run in runs)
        result['results'].append(row)
    return result


def score(author, generated, policy, stages, reference=None):
    tolerance = policy['relative_tolerance']
    if not 0 <= tolerance <= 1:
        raise ValueError('relative_tolerance must be between 0 and 1')
    report = {'policy': policy, 'published_reference': reference,
              'published_reference_used_for_pass_fail': False,
              'execution_rate': sum(s.get('status') == 'evaluated' for s in stages.values()) / 2,
              'stages': stages, 'models': [], 'method_fidelity': 'not automatically established',
              'copying_assessment': 'not automatically established; inspect source and action traces'}
    if author is None or generated is None:
        report.update(outcome='execution_failure', all_metrics_within_tolerance=False)
        return report
    if policy['require_prediction_replay'] and not (author.get('replay_verified') and generated.get('replay_verified')):
        raise ValueError('Benchmark requires independent inference replay for both stages')
    if author.get('seeds') is not None or generated.get('seeds') is not None:
        if (author.get('seeds') != generated.get('seeds') or
                author.get('run_count') != 3 or generated.get('run_count') != 3 or
                author.get('aggregation') != 'arithmetic_mean' or
                generated.get('aggregation') != 'arithmetic_mean'):
            raise ValueError('Comparison requires the same three seeds and aggregation')
        for metrics in (author, generated):
            checked = average_runs(metrics['per_seed'], metrics['seeds'], metrics['protocol_sha256'])
            if checked['results'] != metrics['results']:
                raise ValueError('Aggregate metrics differ from per-seed results')
        for a_run, g_run in zip(author['per_seed'], generated['per_seed']):
            if a_run['metrics']['protocol_sha256'] != g_run['metrics']['protocol_sha256']:
                raise ValueError('Comparison refused: different seed-run protocol')
        report.update(seeds=author['seeds'], run_count=3, aggregation='arithmetic_mean')
    for field in ('protocol_sha256', 'dataset_sha256', 'prediction_shape'):
        if author[field] != generated[field]:
            raise ValueError(f'Comparison refused: different {field}')
    a = {row['model']: row for row in author['results']}
    g = {row['model']: row for row in generated['results']}
    if a.keys() != g.keys():
        raise ValueError('Comparison refused: different model coverage')
    for model, original in a.items():
        candidate = g[model]
        metrics = {}
        for metric in policy['metrics']:
            av, gv = original[metric], candidate[metric]
            if not all(math.isfinite(x) and x >= 0 for x in (av, gv)):
                raise ValueError('Invalid comparison metric')
            gap = relative_gap(gv, av)
            metrics[metric] = {'author': av, 'generated': gv, 'difference': gv-av,
                               'relative_gap': gap, 'absolute_relative_gap': abs(gap) if gap is not None else None,
                               'within_tolerance': gap is not None and abs(gap) <= tolerance + 1e-12}
        report['models'].append({'model': model, 'metrics': metrics})
    matched = all(metric['within_tolerance'] for row in report['models'] for metric in row['metrics'].values())
    report.update(outcome='numerical_match' if matched else 'metric_mismatch', all_metrics_within_tolerance=matched)
    return report
