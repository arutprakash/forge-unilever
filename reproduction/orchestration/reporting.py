"""Pure report rendering: no clocks, model calls, or inferred measurements."""
import copy
import json
from pathlib import Path

from .state import STAGES


def review_consistency(state):
    """Compare final-attempt readiness with the independent final review.

    Score changes are surfaced as differences, not proof that either review is right.
    Earlier rejected attempts describe different source and are not compared.
    """
    readiness = (state.get('stages', {}).get('reproduction', {})
                 .get('final_validation', {}).get('semantic'))
    final = state.get('alignment')
    if not readiness or not final:
        return {'status': 'unavailable', 'approval_changed': None, 'rubric_changes': {}}
    changes = {}
    for category in sorted(set(readiness['rubric']) | set(final['rubric'])):
        before = readiness['rubric'].get(category)
        after = final['rubric'].get(category)
        if before is None or after is None or before.get('score') != after.get('score'):
            changes[category] = {'readiness': before, 'final': after}
    changed = readiness['approved'] != final['approved']
    return {'status': 'differences' if changed or changes else 'consistent',
            'approval_changed': changed, 'rubric_changes': changes}


def make_report(state, details=None):
    failure = state.get('failure')
    evaluation = state.get('evaluation', {})
    return copy.deepcopy({
        'schema_version': 1, 'paper_id': state['paper_id'], 'agent_id': state['agent'],
        'protocol_id': state.get('protocol', {}).get('identifier'),
        'status': 'partial' if failure else 'complete',
        'stages': {name: state.get('stages', {}).get(name, {'status': 'not_started'}) for name in STAGES},
        'artifacts': state.get('artifacts', {}),
        'reference_metrics': evaluation.get('metrics', {}).get('reference'),
        'reproduction_metrics': evaluation.get('metrics', {}).get('reproduction'),
        'metric_differences': evaluation.get('comparison'),
        'qualitative_alignment': state.get('alignment'), 'failure': failure,
        'review_consistency': review_consistency(state),
        'execution_details': details,
        'resource_usage': None, 'resource_usage_note': 'Not measured by the host orchestrator.',
    })


def write_report(directory, report):
    directory = Path(directory)
    text = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + '\n'
    (directory / 'graph-report.json').write_text(text)
    lines = [f'# Forge: {report["paper_id"]}', '', f'Status: {report["status"]}',
             f'Agent: {report["agent_id"]}', f'Protocol: {report["protocol_id"]}', '',
             '| Stage | Status |', '|---|---|']
    lines += [f'| {name} | {value["status"]} |' for name, value in report['stages'].items()]
    if report['failure']:
        lines += ['', 'Failure: ' + report['failure']['reason']]
    consistency = report['review_consistency']
    lines += ['', 'Readiness/final review comparison: ' + consistency['status'] + '.']
    if consistency['status'] == 'differences':
        if consistency['approval_changed']:
            lines += ['Approval changed between readiness and final review.']
        if consistency['rubric_changes']:
            lines += ['Changed rubric scores: ' + ', '.join(consistency['rubric_changes']) + '.']
        lines += ['Both judgments are retained in graph-report.json; differences require inspection.']
    lines += ['', 'Quantitative results and qualitative alignment are recorded separately in graph-report.json.',
              'Unavailable measurements are null.', '']
    (directory / 'GRAPH-RESULTS.md').write_text('\n'.join(lines))
