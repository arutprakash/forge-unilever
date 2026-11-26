"""StateGraph workflows with explicit private-state projections and bounded loops.

Backend methods are host-controlled services, not LangChain agents. Only plan,
execute and review/judge methods need model reasoning. Other methods are Python.
"""
import copy
import subprocess
import time

from langgraph.graph import END, START, StateGraph

from .reporting import make_report
from .state import (Budgets, EvaluationState, ParentState, PlanningState, PipelineError,
                    ReferenceState, ReproductionState, freeze, thaw, worker_request)


def failure(stage, exc):
    categories = {'planning': 'unsupported_paper', 'reference': 'reference_execution',
                  'reproduction': 'reproduction_execution', 'evaluation': 'evaluation',
                  'alignment': 'alignment'}
    category = ('infrastructure' if isinstance(exc, OSError) else
                'budget_exhausted' if isinstance(exc, subprocess.TimeoutExpired) else categories.get(stage, 'infrastructure'))
    return {'stage': stage, 'category': getattr(exc, 'category', category),
            'reason': str(exc)}


def check_review(value):
    if not isinstance(value, dict) or set(value) != {'approved', 'feedback', 'rubric'}:
        raise ValueError('Review must contain approved, feedback and rubric')
    if type(value['approved']) is not bool or not isinstance(value['feedback'], list):
        raise ValueError('Malformed structured review')
    if not all(isinstance(x, str) for x in value['feedback']) or not isinstance(value['rubric'], dict):
        raise ValueError('Malformed review feedback/rubric')
    if not value['approved'] and not value['feedback']:
        raise ValueError('Rejected review must provide feedback')
    return copy.deepcopy(value)


def planning_graph(backend, budgets):
    def plan(s):
        try:
            candidate = backend.plan(copy.deepcopy(s['request']), s.get('feedback', []), s.get('attempts', 0))
            return {'candidate': candidate, 'feedback': [], 'attempts': s.get('attempts', 0) + 1}
        except (ValueError, KeyError, TypeError) as exc:
            # The legacy design worker validates before returning. Feed those
            # validation errors back through the same bounded planning loop.
            return {'candidate': {}, 'feedback': [str(exc)], 'attempts': s.get('attempts', 0) + 1}

    def validate(s):
        try:
            candidate = backend.validate_protocol(copy.deepcopy(s['candidate']))
            review = check_review(backend.review_protocol(copy.deepcopy(s['request']), candidate))
            feedback = review['feedback'] if not review['approved'] else []
            result = {'deterministic': True, 'semantic': review, 'approved': not feedback}
            return {'candidate': candidate, 'feedback': feedback,
                    'validations': s.get('validations', []) + [result]}
        except PipelineError:
            raise
        except (ValueError, TypeError, KeyError) as exc:
            feedback = s.get('feedback', []) + [str(exc)]
            return {'feedback': feedback, 'validations': s.get('validations', []) +
                    [{'deterministic': False, 'approved': False, 'feedback': feedback}]}

    def route(s):
        if not s['feedback']:
            return 'freeze'
        return 'plan' if s['attempts'] <= budgets.planning_repairs else 'exhausted'

    g = StateGraph(PlanningState)
    g.add_node('plan', plan)
    g.add_node('validate', validate)
    g.add_node('freeze', lambda s: {'protocol': freeze(s['candidate'])})
    g.add_node('exhausted', lambda s: {'failure': failure('planning', PipelineError(
        'unsupported_paper', 'Protocol repair budget exhausted: ' + '; '.join(s['feedback'])))})
    g.add_edge(START, 'plan')
    g.add_edge('plan', 'validate')
    g.add_conditional_edges('validate', route, ['freeze', 'plan', 'exhausted'])
    g.add_edge('freeze', END)
    g.add_edge('exhausted', END)
    return g.compile(checkpointer=False, name='planning')


def execution_graph(worker, mode, budgets):
    """Same workflow, separately bound services and fresh local state per mode."""
    def execute(s):
        request = copy.deepcopy(s['request'])
        thaw(request['protocol'])
        # Every attempt starts a fresh workspace. Preserve all prior requirements
        # so a later repair cannot silently drop an earlier requested correction.
        feedback = list(dict.fromkeys(item for validation in s.get('validations', [])
                                      for item in validation.get('feedback', [])))
        request.update(attempt=s.get('attempts', 0), feedback=feedback)
        try:
            artifact = worker.execute(request)
            return {'artifact': artifact, 'attempts': request['attempt'] + 1, 'feedback': []}
        except PipelineError:
            raise
        except (RuntimeError, ValueError, KeyError, TypeError) as exc:
            return {'artifact': '', 'attempts': request['attempt'] + 1, 'feedback': [str(exc)]}

    def validate(s):
        feedback = list(s.get('feedback', []))
        result = {'deterministic': False, 'semantic': None, 'approved': False}
        if s.get('artifact'):
            try:
                feedback = worker.validate(s['artifact'], thaw(s['request']['protocol']))
                result['deterministic'] = not feedback
                if not feedback:
                    review = check_review(worker.review(s['artifact'], thaw(s['request']['protocol'])))
                    result['semantic'] = review
                    if not review['approved']:
                        feedback = review['feedback']
            except PipelineError:
                raise
            except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                feedback = [str(exc)]
        result.update(approved=not feedback, feedback=feedback)
        return {'feedback': feedback, 'validations': s.get('validations', []) + [result]}

    def route(s):
        if not s['feedback']:
            return END
        return 'execute' if s['attempts'] <= budgets.execution_repairs else 'exhausted'

    g = StateGraph(ReferenceState if mode == 'reference' else ReproductionState)
    g.add_node('execute', execute)
    g.add_node('validate', validate)
    g.add_node('exhausted', lambda s: {'failure': failure(mode, RuntimeError(
        'Execution repair budget exhausted: ' + '; '.join(s['feedback'])))})
    g.add_edge(START, 'execute')
    g.add_edge('execute', 'validate')
    g.add_conditional_edges('validate', route, [END, 'execute', 'exhausted'])
    g.add_edge('exhausted', END)
    return g.compile(checkpointer=False, name=mode)


def evaluation_graph(backend):
    def train(s):
        return {'trained': {mode: backend.train(mode, artifact, thaw(s['protocol']))
                            for mode, artifact in s['artifacts'].items()}}

    def evaluate(s):
        # Partial measurements survive if evaluation of the second worker fails.
        metrics = {}
        try:
            for mode, artifact in s['trained'].items():
                metrics[mode] = backend.evaluate(mode, artifact, thaw(s['protocol']))
            return {'metrics': metrics, 'comparison': backend.compare(copy.deepcopy(metrics))}
        except Exception as exc:
            return {'metrics': metrics, 'failure': failure('evaluation', exc)}

    g = StateGraph(EvaluationState)
    g.add_node('train', train)
    g.add_node('evaluate', evaluate)
    g.add_edge(START, 'train')
    g.add_edge('train', 'evaluate')
    g.add_edge('evaluate', END)
    return g.compile(checkpointer=False, name='evaluation')


def build_graph(backend, budgets=None, checkpointer=None):
    budgets = budgets or Budgets()
    planning = planning_graph(backend, budgets)
    executions = {mode: execution_graph(backend.worker(mode), mode, budgets)
                  for mode in ('reference', 'reproduction')}
    evaluation = evaluation_graph(backend)

    def guarded(stage, operation):
        def call(s):
            started = time.monotonic()
            result = {}
            try:
                if 'protocol' in s:
                    thaw(s['protocol'])
                result = operation(copy.deepcopy(s))
            except Exception as exc:
                result['failure'] = failure(stage, exc)
            details = result.pop('_details', {})
            details.update(status='failed' if result.get('failure') else 'complete',
                           elapsed_seconds=time.monotonic() - started)
            result['stages'] = {**s.get('stages', {}), stage: details}
            backend.event(stage, details)
            return result
        return call

    def plan(s):
        request = {'paper': s['inputs']['paper'], 'dataset': s['inputs']['dataset']}
        result = planning.invoke({'request': request}, {'recursion_limit': budgets.recursion_limit})
        out = {'_details': attempt_details(result)}
        if result.get('failure'):
            out['failure'] = result['failure']
        else:
            backend.freeze(copy.deepcopy(result['protocol']))
            out['protocol'] = result['protocol']
        return out

    def execute(mode):
        def call(s):
            result = executions[mode].invoke({'request': worker_request(s)},
                                            {'recursion_limit': budgets.recursion_limit})
            out = {'_details': attempt_details(result)}
            if result.get('artifact'):
                out['artifacts'] = {**s.get('artifacts', {}), mode: result['artifact']}
            if result.get('failure'):
                out['failure'] = result['failure']
            return out
        return call

    def evaluate(s):
        result = evaluation.invoke({'protocol': s['protocol'], 'artifacts': s['artifacts']})
        out = {'evaluation': {key: result.get(key) for key in ('metrics', 'comparison')}}
        if result.get('failure'):
            out['failure'] = result['failure']
        return out

    def judge(s):
        # Final, tool-free judgment. No return edge to coding workers.
        return {'alignment': check_review(backend.judge(s['artifacts']['reproduction'], thaw(s['protocol'])))}

    def report(s):
        stages = {**s.get('stages', {}), 'report': {'status': 'complete'}}
        value = make_report({**s, 'stages': stages}, backend.details())
        backend.report(value)
        return {'report': value, 'stages': stages}

    def handle_failure(s):
        backend.event('failure', s['failure'])
        return {}

    g = StateGraph(ParentState)
    for stage, operation in (('planning', plan), ('reference', execute('reference')),
                             ('reproduction', execute('reproduction')), ('evaluation', evaluate), ('alignment', judge)):
        g.add_node(stage, guarded(stage, operation))
    g.add_node('failure_handler', handle_failure)
    g.add_node('report', report)
    order = ['planning', 'reference', 'reproduction', 'evaluation', 'alignment', 'report']
    g.add_edge(START, order[0])
    for current, following in zip(order, order[1:]):
        g.add_conditional_edges(current, lambda s, next_stage=following:
                               'failure_handler' if s.get('failure') else next_stage,
                               ['failure_handler', following])
    g.add_edge('failure_handler', 'report')
    g.add_edge('report', END)
    return g.compile(checkpointer=checkpointer, name='forge')


def attempt_details(result):
    validations = result.get('validations', [])
    return {'attempts': result.get('attempts', 0), 'repair_attempts': max(0, result.get('attempts', 0) - 1),
            'first_validation': validations[0] if validations else None,
            'final_validation': validations[-1] if validations else None,
            'validation_history': validations,
            'assistance': {'feedback_rounds': sum(not v['approved'] for v in validations),
                           'feedback_items': sum(len(v.get('feedback', [])) for v in validations)}}
