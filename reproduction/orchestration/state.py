"""Small serializable orchestration contracts. Workers never receive parent state."""
from dataclasses import dataclass
import hashlib
import json
from typing import Literal
from typing_extensions import TypedDict

Mode = Literal['reference', 'reproduction']
STAGES = ('planning', 'reference', 'reproduction', 'evaluation', 'alignment', 'report')


class Failure(TypedDict):
    stage: str
    category: str
    reason: str


class PipelineError(RuntimeError):
    def __init__(self, category, reason):
        super().__init__(reason)
        self.category = category


@dataclass(frozen=True)
class Budgets:
    planning_repairs: int = 2
    execution_repairs: int = 2
    stage_timeout_seconds: int = 7200

    def __post_init__(self):
        for value in (self.planning_repairs, self.execution_repairs):
            if type(value) is not int or not 0 <= value <= 20:
                raise ValueError('Repair budgets must be integers in [0, 20]')
        if type(self.stage_timeout_seconds) is not int or self.stage_timeout_seconds <= 0:
            raise ValueError('Timeout must be a positive integer')

    @property
    def recursion_limit(self):
        return 30 + 6 * (self.planning_repairs + self.execution_repairs + 2)


class FrozenProtocol(TypedDict):
    identifier: str
    canonical_json: str


def freeze(protocol):
    text = json.dumps(protocol, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return {'identifier': hashlib.sha256(text.encode()).hexdigest(), 'canonical_json': text}


def thaw(protocol):
    if freeze(json.loads(protocol['canonical_json'])) != protocol:
        raise PipelineError('protocol_integrity', 'Frozen protocol fingerprint changed')
    return json.loads(protocol['canonical_json'])


class WorkerRequest(TypedDict):
    paper: str
    dataset: str
    protocol: FrozenProtocol
    agent: str
    attempt: int
    feedback: list[str]


class PlanningState(TypedDict, total=False):
    request: dict
    candidate: dict
    attempts: int
    feedback: list[str]
    validations: list[dict]
    protocol: FrozenProtocol
    failure: Failure


class ExecutionState(TypedDict, total=False):
    request: WorkerRequest
    artifact: str
    attempts: int
    feedback: list[str]
    validations: list[dict]
    failure: Failure


class ReferenceState(ExecutionState):
    """A separate invocation of the shared execution graph, never shared channels."""


class ReproductionState(ExecutionState):
    """Contains only this worker's request and validation history."""


class EvaluationState(TypedDict, total=False):
    protocol: FrozenProtocol
    artifacts: dict[str, str]
    trained: dict[str, str]
    metrics: dict[str, dict]
    comparison: dict
    failure: Failure


class ParentState(TypedDict, total=False):
    paper_id: str
    agent: str
    # Only neutral file identifiers; author config stays in host adapter closures.
    inputs: dict[str, str]
    protocol: FrozenProtocol
    artifacts: dict[str, str]
    stages: dict[str, dict]
    evaluation: dict
    alignment: dict
    failure: Failure
    report: dict


def worker_request(state):
    """Explicit allowlist. Never use **state or pass artifact/audit directories."""
    return {'paper': state['inputs']['paper'], 'dataset': state['inputs']['dataset'],
            'protocol': dict(state['protocol']), 'agent': state['agent'],
            'attempt': 0, 'feedback': []}
