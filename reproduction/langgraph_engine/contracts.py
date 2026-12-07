"""Typed boundaries between untrusted agent artifacts and trusted routers."""
from pathlib import Path
import hashlib
import json
import math
import re

from configuration import validate_protocol

VERDICTS = {'pass', 'repairable', 'unsupported', 'inconclusive'}
ADAPTERS = {
    'point_forecasting': {'supported': True, 'metrics': ['mse', 'mae'], 'outputs': 'streamed standardized point forecasts'},
    'exogenous_forecasting': {'supported': False, 'reason': 'Requires independently validated target/covariate evaluator.'},
    'conformal_prediction': {'supported': False, 'reason': 'Requires calibration and coverage/width evaluator.'},
    'probabilistic_forecasting': {'supported': False, 'reason': 'Requires sample output contract and CRPS evaluator.'},
    'imputation': {'supported': False, 'reason': 'Requires mask protocol and missing-entry evaluator.'},
    'classification': {'supported': False, 'reason': 'Requires label/split contracts and classification evaluator.'},
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def identity(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read_json(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 2_000_000:
        raise ValueError(f'Unsafe or oversized JSON: {path}')
    return json.loads(path.read_text())


def safe_file(root, relative):
    root = Path(root).resolve()
    p = Path(relative)
    if p.is_absolute() or not p.parts or any(x in ('..', '') for x in p.parts):
        raise ValueError('Artifact paths must be workspace-relative')
    candidate = root
    for part in p.parts:
        candidate /= part
        if candidate.is_symlink():
            raise ValueError('Symlink artifact rejected')
    if not candidate.is_file() or not candidate.resolve().is_relative_to(root):
        raise ValueError(f'Missing artifact: {relative}')
    return candidate


def review(value, artifact_hash, branch_role=None):
    required = {'verdict', 'artifact_hash', 'findings', 'unknowns'}
    if not required.issubset(value) or set(value) - required - {'paper_discrepancies'}:
        raise ValueError('Verifier output has invalid fields')
    if value['verdict'] not in VERDICTS or value['artifact_hash'] != artifact_hash:
        raise ValueError('Verifier verdict does not bind to reviewed artifacts')
    if not isinstance(value['findings'], list) or not isinstance(value['unknowns'], list):
        raise ValueError('Verifier evidence must be lists')
    for item in value['findings']:
        if not isinstance(item, dict) or not {'criterion', 'evidence', 'issue', 'requested_check'} <= item.keys():
            raise ValueError('Invalid verifier finding')
        if not isinstance(item['evidence'], list) or not item['evidence']:
            raise ValueError('Findings require evidence references')
    discrepancies = value.get('paper_discrepancies', [])
    if not isinstance(discrepancies, list):
        raise ValueError('paper_discrepancies must be a list')
    if discrepancies and branch_role not in (None, 'author_reference', 'result_review'):
        raise ValueError('paper_discrepancies is reserved for author-reference reviews and final result summaries; paper-only issues belong in blocking findings')
    for row in discrepancies:
        if (not isinstance(row, dict) or set(row) != {'choice', 'description', 'paper_evidence', 'author_evidence'} or
                not all(isinstance(row[key], str) and row[key].strip() for key in ('choice', 'description')) or
                not all(isinstance(row[key], list) and row[key] and
                        all(isinstance(item, str) and item.strip() for item in row[key])
                        for key in ('paper_evidence', 'author_evidence'))):
            raise ValueError('Paper discrepancies require paper and author evidence')
    if value['verdict'] == 'pass' and (value['findings'] or value['unknowns']):
        raise ValueError('Pass requires no unresolved findings/unknowns')
    return value


def specification(value):
    if not isinstance(value, dict) or not {'method', 'task', 'evidence', 'assets', 'uncertainties'} <= value.keys():
        raise ValueError('Missing method specification fields')
    if not isinstance(value['evidence'], list) or not value['evidence']:
        raise ValueError('Paper evidence is required')
    if not all(isinstance(value[k], list) for k in ('assets', 'uncertainties')):
        raise ValueError('Assets/uncertainties must be lists')
    return value


def contract(value):
    expected = {'mode', 'adapter', 'protocol', 'method_settings', 'rubric', 'assumptions', 'unresolved', 'target_claim'}
    if set(value) != expected:
        raise ValueError(f'Contract fields must be {sorted(expected)}')
    if value['mode'] not in ('controlled', 'published') or value['adapter'] not in ADAPTERS:
        raise ValueError('Unknown mode/adapter')
    if not ADAPTERS[value['adapter']]['supported']:
        return value  # Router records unsupported rather than coercing the task.
    value['protocol'] = validate_protocol(value['protocol'])
    if not isinstance(value['method_settings'], dict) or not value['method_settings']:
        raise ValueError('Explicit method-specific settings are required')
    choices = value['method_settings'].get('paper_choices')
    if not isinstance(choices, dict) or not choices:
        raise ValueError('method_settings.paper_choices must distinguish explicit requirements from assumptions')
    for name, choice in choices.items():
        if (not isinstance(name, str) or not isinstance(choice, dict) or
                not {'status', 'value', 'evidence'}.issubset(choice) or
                set(choice) - {'status', 'value', 'evidence', 'support'} or
                choice['status'] not in ('explicit', 'assumption', 'unspecified', 'not_applicable') or
                not isinstance(choice['evidence'], list)):
            raise ValueError('Invalid paper choice evidence classification')
        if choice['status'] == 'explicit' and not choice['evidence']:
            raise ValueError('Explicit method choices require paper evidence')
        if choice['status'] == 'explicit':
            support = choice.get('support')
            if (not isinstance(support, dict) or set(support) != {'page', 'quote'} or
                    type(support['page']) is not int or support['page'] < 1 or
                    not isinstance(support['quote'], str) or not support['quote'].strip()):
                raise ValueError('Explicit method choices require support with a 1-based PDF page and literal quote')
        if choice['status'] in ('unspecified', 'not_applicable') and choice['value'] is not None:
            raise ValueError('Unspecified choices cannot impose architecture values')
    if not isinstance(value['rubric'], list) or len(value['rubric']) != 5:
        raise ValueError('Freeze exactly five paper-derived rubric criteria')
    for i, point in enumerate(value['rubric'], 1):
        if set(point) != {'id', 'criterion', 'evidence', 'max_score'} or point['id'] != i or point['max_score'] != 20:
            raise ValueError('Rubric IDs must be 1..5, each worth 20')
        if not isinstance(point['evidence'], list) or not point['evidence']:
            raise ValueError('Each criterion requires paper evidence')
    for name in ('assumptions', 'unresolved'):
        if not isinstance(value[name], list):
            raise ValueError(f'{name} must be a list')
    if value['mode'] == 'published' and (value['assumptions'] or value['unresolved']):
        raise ValueError('Published mode requires resolved settings; use controlled mode for explicit adaptations')
    return value


def commands(value, models):
    if not isinstance(value, list) or [r.get('model') for r in value] != models:
        raise ValueError('Entrypoint coverage/order must equal protocol models')
    for row in value:
        if set(row) != {'model', 'argv'} or not isinstance(row['argv'], list) or len(row['argv']) < 2:
            raise ValueError('Entrypoint must contain model and argv')
        if row['argv'][0] not in ('python', 'python3') or not all(isinstance(s, str) and len(s) < 4096 for s in row['argv']):
            raise ValueError('Only bounded Python argv entrypoints accepted')
        if row['argv'][1].startswith('-') or Path(row['argv'][1]).is_absolute() or '..' in Path(row['argv'][1]).parts:
            raise ValueError('Entrypoint must be a relative Python source file')
    return value


def blueprint(root, models):
    value = read_json(safe_file(root, 'blueprint.json'))
    if set(value) != {'source_files', 'train_commands', 'inference_commands', 'inference_files'}:
        raise ValueError('Invalid blueprint schema')
    for group in ('source_files', 'inference_files'):
        names = value[group]
        if not isinstance(names, list) or not names or len(names) > 1000 or len(set(names)) != len(names):
            raise ValueError('Invalid source/checkpoint list')
        for name in names:
            if not isinstance(name, str) or Path(name).is_absolute() or '..' in Path(name).parts:
                raise ValueError('Unsafe blueprint file')
    for name in value['source_files']:
        p = safe_file(root, name)
        if p.suffix not in ('.py', '.json', '.txt', '.toml') or p.stat().st_size > 2_000_000:
            raise ValueError('Only bounded source/configuration files accepted')
    commands(value['train_commands'], models)
    commands(value['inference_commands'], models)
    for row in value['train_commands'] + value['inference_commands']:
        if row['argv'][1] not in value['source_files']:
            raise ValueError('Entrypoints must be declared source files')
    return value


def release(value):
    if set(value) != {'version', 'planner_checks', 'implementation_checks', 'review_checks'}:
        raise ValueError('Release may change checks only, not tools, permissions, metrics or budgets')
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', value['version']):
        raise ValueError('Invalid release version')
    for key in ('planner_checks', 'implementation_checks', 'review_checks'):
        if not isinstance(value[key], list) or not value[key] or len(value[key]) > 30:
            raise ValueError('Release checks must be bounded lists')
        if not all(isinstance(x, str) and 0 < len(x) <= 1000 for x in value[key]):
            raise ValueError('Invalid release check')
    return value
