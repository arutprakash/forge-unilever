"""Trusted execution contracts and validation shared by host stages and tests."""
import math
import json
from pathlib import Path

from .contracts import safe_file


def execution_contract(protocol=None):
    return {
        'owner': 'trusted Forge host; not candidate implementation',
        'seeds': protocol.get('seeds', []) if protocol else 'three shared protocol seeds',
        'training': 'Host invokes each model command once per seed in a fresh workspace. Read active protocol.seed at runtime; do not loop over protocol.seeds.',
        'training_preprocessing': 'Training receives raw train+validation CSV rows, not standardized values. Candidate fits per-feature mean and population std on rows [0, train_end), replaces zero std by one, and standardizes its train/validation inputs and targets. The host does not supply a scaler or standardized training CSV.',
        'inference': 'Host uses that seed workspace checkpoint snapshot with the same streaming argv. Predictors need no seed selector or CSV. Two fresh passes must agree.',
        'evaluation': 'Host standardizes using training rows only, streams every stride-one test window in order, validates shape/finiteness/replay, and computes element-weighted MSE/MAE.',
        'aggregation': 'Arithmetic mean of per-seed MSE/MAE, not metrics of averaged forecasts. Every model and all three seeds must succeed in both branches.',
        'review': 'Judge candidate source for its declared responsibilities. Trusted host evaluation code is supplied separately under /evidence to reviewers; no test data is mounted.',
        'closed_form_evidence': {
            'fields': ['model','seed','solver','validation_mse','checkpoint'],
            'solver': 'Nonempty description of the actual solver/library/regularization, not an enum or a copy of protocol.optimizer. Source review establishes fitting-method fidelity; a label cannot prove it.',
            'stdout': 'One event=solver record per model invocation with matching model, seed, solver, validation_mse and actual train_windows/validation_windows.',
        },
    }


def validate_training(workspace, blueprint, protocol):
    from .contracts import read_json
    record = read_json(safe_file(workspace, 'training-evidence.json'))
    models = record.get('models')
    if not isinstance(models, list) or [row.get('model') for row in models] != protocol['models']:
        raise ValueError('Training evidence lacks model coverage/order')
    for model in models:
        if type(model.get('seed')) is not int or model['seed'] != protocol['seed']:
            raise ValueError('Training evidence must identify the active seed')
        checkpoint = model.get('checkpoint')
        if checkpoint not in blueprint['inference_files']:
            raise ValueError('Selected checkpoint is not declared for final inference')
        safe_file(workspace, checkpoint)
        if protocol['training']['optimizer'] in ('OLS', 'Ridge'):
            solver=model.get('solver')
            if not isinstance(solver,str) or not solver.strip() or len(solver)>1000:
                raise ValueError(f'Closed-form training evidence for {model["model"]!r} needs a nonempty solver description (at most 1000 characters); observed {solver!r}. Describe the actual solver, e.g. sklearn LinearRegression (dense SVD). It need not equal protocol.optimizer.')
            finite_metric(model.get('validation_mse'))
            continue
        epochs = model.get('epochs')
        if not isinstance(epochs, list) or not epochs or len(epochs) > protocol['training']['max_epochs']:
            raise ValueError('Invalid epoch evidence')
        for index, row in enumerate(epochs, 1):
            lr = protocol['training']['learning_rate']
            schedule = protocol['training']['schedule']
            if isinstance(schedule, dict):
                lr *= schedule['factor'] ** max(0, index - schedule['start_epoch'] + 1)
            observed = row.get('learning_rate')
            if (type(row.get('epoch')) is not int or row['epoch'] != index or
                    type(observed) not in (int, float) or not math.isfinite(observed) or
                    not math.isclose(observed, lr, rel_tol=1e-8)):
                raise ValueError('Observed epoch declaration violates schedule')
            finite_metric(row.get('validation_mse'))
        best = min(epochs, key=lambda row: row['validation_mse'])['epoch']
        if type(model.get('selected_epoch')) is not int or model['selected_epoch'] != best:
            raise ValueError('Checkpoint selection declaration violates validation rule')
    logs = []
    for path in sorted(Path(workspace).parent.glob('*-training.log')):
        for line in path.read_text().splitlines():
            try: row = json.loads(line)
            except ValueError: continue
            if isinstance(row, dict) and row.get('event') in ('epoch', 'solver'):
                logs.append(row)
    expected_train = protocol['split']['train_end'] - protocol['lookback'] - protocol['horizon'] + 1
    expected_validation = protocol['split']['validation_end'] - protocol['split']['train_end'] - protocol['horizon'] + 1
    for model in models:
        observed = [row for row in logs if row.get('model') == model['model']]
        expected = model.get('epochs') if protocol['training']['optimizer'] not in ('OLS','Ridge') else [model]
        if len(observed) != len(expected):
            raise ValueError('Training stdout must record every actual epoch or solver invocation')
        for actual, declared in zip(observed, expected):
            if (actual.get('seed') != protocol['seed'] or
                    actual.get('train_windows') != expected_train or
                    actual.get('validation_windows') != expected_validation):
                raise ValueError('Training log seed/window coverage differs from protocol')
            keys = ('solver','validation_mse') if protocol['training']['optimizer'] in ('OLS','Ridge') else ('epoch','learning_rate','validation_mse')
            if any(actual.get(key) != declared.get(key) for key in keys):
                raise ValueError('Training log differs from epoch/solver declarations')
    return record


def finite_metric(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError('Invalid validation metric')


def review_reason(value):
    parts = [str(value.get('reason') or '')]
    parts += [str(row.get('issue', '')) for row in value.get('findings', [])]
    parts += [str(row) for row in value.get('unknowns', [])]
    return '; '.join(part for part in parts if part)


def can_repair_review(value):
    """Preserve an inconclusive verdict while allowing an actionable pre-test repair."""
    return value.get('verdict') == 'repairable' or (
        value.get('verdict') == 'inconclusive' and bool(value.get('findings')) and
        all(isinstance(row.get('requested_check'), str) and row['requested_check'].strip()
            for row in value['findings']))
