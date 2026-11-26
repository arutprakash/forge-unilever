"""Explicit simulation backend. Never used as a production Docker fallback."""
import copy
import json
from pathlib import Path

from benchmark import score
from configuration import validate_protocol
from .reporting import write_report
from .state import freeze


def approved():
    return {'approved': True, 'feedback': [], 'rubric': {'mock': {'score': 4, 'rationale': 'Simulated'}}}


class MockWorker:
    def __init__(self, mode):
        self.mode, self.requests = mode, []
        self.failures = 0

    def execute(self, request):
        self.requests.append(copy.deepcopy(request))
        return f'mock://{self.mode}/{request["attempt"]}'

    def validate(self, artifact, protocol):
        if self.failures and len(self.requests) <= self.failures:
            return ['Mock smoke test failed']
        return []

    def review(self, artifact, protocol):
        return approved()


class MockBackend:
    def __init__(self, directory=None):
        base = Path(__file__).resolve().parents[1]
        self.protocol = json.loads((base / 'presets/dlinear-etth1.json').read_text())['protocol']
        self.policy = json.loads((base / 'benchmark-policy.json').read_text())
        self.directory = directory
        self.workers = {mode: MockWorker(mode) for mode in ('reference', 'reproduction')}
        self.plan_failures, self.plan_calls = 0, 0
        self.events, self.training_calls = [], []

    def worker(self, mode):
        return self.workers[mode]

    def plan(self, request, feedback, attempt):
        self.plan_calls += 1
        if self.plan_calls <= self.plan_failures:
            return {}
        return copy.deepcopy(self.protocol)

    def validate_protocol(self, protocol):
        return validate_protocol(protocol)

    def review_protocol(self, request, protocol):
        return approved()

    def freeze(self, protocol):
        self.frozen = copy.deepcopy(protocol)

    def train(self, mode, artifact, protocol):
        self.training_calls.append(mode)
        return artifact

    def evaluate(self, mode, artifact, protocol):
        return {'protocol_sha256': freeze(protocol)['identifier'], 'dataset_sha256': 'mock-data',
                'prediction_shape': [2, protocol['horizon'], len(protocol['features'])],
                'replay_verified': True, 'results': [
                    {'model': name, 'mse': .5, 'mae': .4} for name in protocol['models']]}

    def compare(self, metrics):
        return score(metrics['reference'], metrics['reproduction'], self.policy,
                     {'author': {'status': 'evaluated'}, 'paper-only': {'status': 'evaluated'}})

    def judge(self, artifact, protocol):
        return approved()

    def event(self, stage, details):
        self.events.append((stage, copy.deepcopy(details)))

    def details(self):
        return {'simulation': True, 'token_usage': None, 'reference_modifications': None}

    def report(self, value):
        self.last_report = value
        if self.directory:
            write_report(self.directory, value)


def initial_state():
    return {'paper_id': 'mock-paper', 'agent': 'mock-agent',
            'inputs': {'paper': 'mock://paper.pdf', 'dataset': 'mock://dataset.csv'}}
