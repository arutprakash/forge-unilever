"""Graph entry point and deliberately small coding-backend registry."""
from importlib.util import find_spec
from pathlib import Path
import shutil

from .state import Budgets, thaw

# A factory must return the same trusted service interface as DockerBackend.
# Workers from external backends must preserve the DockerWorker isolation contract.
BACKENDS = {}


def register_backend(name, factory):
    if name in BACKENDS or name == 'codex':
        raise ValueError('Backend already registered: ' + name)
    BACKENDS[name] = factory


def validate_options(config):
    if find_spec('langgraph') is None:
        raise ValueError('LangGraph requires Python >=3.10 and pip install -r reproduction/requirements-orchestration.txt')
    if config.get('agent_backend', 'codex') not in {'codex', *BACKENDS}:
        raise ValueError('Unknown coding backend; register a trusted backend factory first')
    return Budgets(config.get('planning_repairs', 2), config.get('execution_repairs', 2),
                   config['stage_timeout_seconds'])


def run_graph(config, root, inputs, model, login, docker, manifest):
    from .graphs import build_graph
    from .docker_backend import DockerBackend
    import pipeline as p

    budgets = validate_options(config)
    factory = BACKENDS.get(config.get('agent_backend', 'codex'), DockerBackend)
    backend = factory(config, root, inputs, model, login, docker, manifest, budgets)
    graph = build_graph(backend, budgets)
    state = graph.invoke({'paper_id': config['experiment'],
                          'agent': config.get('agent_backend', 'codex') + ':' + (model or 'default'),
                          'inputs': {'paper': str(inputs / 'paper.pdf'), 'dataset': str(inputs / 'dataset.csv')}},
                         {'recursion_limit': budgets.recursion_limit})
    if state.get('protocol'):
        config['protocol'] = thaw(state['protocol'])
    outputs, statuses = {}, {}
    for mode, stage, target in (('reference', 'author', root / 'author/run'),
                                ('reproduction', 'paper-only', root / 'paper-only')):
        artifact = state.get('artifacts', {}).get(mode)
        if artifact:
            # Maintain the legacy export/AutoReproduce directory contract.
            # Reject links before copying untrusted workspace contents.
            source = Path(artifact)
            if any(path.is_symlink() for path in source.rglob('*')):
                # The graph report still retains the artifact reference. Never follow links.
                docker.journal.emit('compatibility_export_skipped', mode=mode, reason='symlink in workspace')
            else:
                shutil.copytree(source, target)
        outputs[stage] = (state.get('evaluation', {}).get('metrics') or {}).get(mode)
        statuses[stage] = {'status': 'evaluated' if outputs[stage] else 'not_evaluated'}
    p.write_report(root, config, outputs['author'], outputs['paper-only'], statuses)
    return state
