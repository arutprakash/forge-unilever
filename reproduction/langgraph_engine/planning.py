"""Paper-grounded target selection, independent of implementation evidence."""
import re

from .methodology import quote_matches


PROTOCOL_SCHEMA = {
    'dataset': 'identifier for supplied CSV',
    'models': ['selected target identifiers; never copy a schema example model'],
    'lookback': 'positive integer', 'horizon': 'positive integer',
    'features': ['exact CSV value headers in order'],
    'split': {key: 'integer raw-row endpoint' for key in ('train_end', 'validation_end', 'test_end')},
    'standardization': 'per-channel training mean and population standard deviation',
    'seed': 42, 'seeds': [42, 43, 44], 'timestamp_column': 'date',
    'interval_seconds': 'positive integer from dataset metadata',
    'training': {
        'optimizer': 'Adam | AdamW | SGD | OLS | Ridge; choose the target estimator',
        'learning_rate': 'positive number; ignored for closed-form solvers',
        'batch_size': 'positive integer', 'max_epochs': 'positive integer',
        'patience': 'positive integer',
        'schedule': 'constant OR {type: exponential, factor: number in (0,1], start_epoch: positive integer}',
        'checkpoint_selection': 'lowest validation MSE',
        'training_shuffle': 'boolean', 'drop_last': False,
    },
    'evaluation': {'units': 'standardized', 'metrics': ['mse', 'mae'], 'stride': 1,
                   'all_test_windows': True, 'test_only_after_selection': True},
}


def target_catalog(specification, pages):
    """Require explicit primary/comparison identity and literal estimator evidence."""
    rows = specification.get('targets')
    if not isinstance(rows, list) or not rows or len(rows) > 40:
        raise ValueError('Understanding must identify primary and comparison targets')
    catalog = {}
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {'id', 'role', 'estimator', 'support'} or
                not isinstance(row['id'], str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,79}', row['id']) or
                row['id'] in catalog or row['role'] not in ('primary', 'comparison') or
                not isinstance(row['estimator'], dict) or set(row['estimator']) != {'kind', 'optimizer'} or
                row['estimator']['kind'] not in ('closed_form', 'iterative') or
                row['estimator']['optimizer'] not in ('Adam', 'AdamW', 'SGD', 'OLS', 'Ridge')):
            raise ValueError('Invalid or duplicate paper target identity/estimator: '+str(row.get('id') if isinstance(row,dict) else row))
        solver = row['estimator']['optimizer'] in ('OLS', 'Ridge')
        if solver != (row['estimator']['kind'] == 'closed_form'):
            raise ValueError('Target estimator kind contradicts its fitting algorithm')
        support = row['support']
        if (not isinstance(support, dict) or set(support) != {'page', 'quote'} or
                type(support['page']) is not int or not 1 <= support['page'] <= len(pages) or
                not isinstance(support['quote'], str) or not support['quote'].strip() or
                not quote_matches(support['quote'], pages[support['page'] - 1])):
            raise ValueError(f'Paper target {row["id"]!r} requires a matching literal quotation and PDF page; support={support!r}')
        catalog[row['id']] = row
    if not any(row['role'] == 'primary' for row in rows):
        raise ValueError('Understanding must identify at least one primary reproduction target')
    return catalog


def validate_targets(value, specification, pages, supplied_models=None, supplied_optimizer=None):
    catalog = target_catalog(specification, pages)
    selected = value['method_settings'].get('target_models')
    if not isinstance(selected, list) or len(selected) != len(value['protocol']['models']):
        raise ValueError('Every protocol model requires an explicit paper target mapping')
    roles = []
    for model, row in zip(value['protocol']['models'], selected):
        if (not isinstance(row, dict) or set(row) != {'model', 'target_id', 'selection_reason'} or
                row['model'] != model or row['target_id'] not in catalog or
                not isinstance(row['selection_reason'], str) or not row['selection_reason'].strip()):
            raise ValueError('Invalid model-to-paper target mapping or model order')
        target = catalog[row['target_id']]
        roles.append(target['role'])
        optimizer=value['protocol']['training']['optimizer']
        controlled_iterative=(target['estimator']['kind']=='iterative' and
                              optimizer in ('Adam','AdamW','SGD') and optimizer==supplied_optimizer)
        if target['estimator']['optimizer'] != optimizer and not controlled_iterative:
            raise ValueError('Protocol optimizer changes the selected paper target estimator')
    if supplied_models is not None:
        if value['protocol']['models'] != supplied_models:
            raise ValueError('Planner changed explicitly supplied model selection')
    elif 'primary' not in roles:
        raise ValueError('Default reproduction cannot select comparison models while omitting the primary paper target')
    return value
