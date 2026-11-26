"""Real StateGraph execution with cheap, explicit workers; no Docker/model calls."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import langgraph
except ImportError:
    langgraph = None

if langgraph is not None:
    from langgraph.checkpoint.memory import InMemorySaver
    from orchestration.graphs import build_graph, execution_graph
    from orchestration.mock import MockBackend, approved, initial_state
    from orchestration.reporting import make_report, write_report
    from orchestration.state import Budgets, PipelineError, freeze, thaw, worker_request


@unittest.skipIf(langgraph is None, 'Install reproduction/requirements-orchestration.txt')
class GraphTests(unittest.TestCase):
    def run_graph(self, backend=None, budgets=None, checkpointer=None):
        backend = backend or MockBackend()
        state = build_graph(backend, budgets, checkpointer).invoke(initial_state(),
                    {'recursion_limit': 300, 'configurable': {'thread_id': 'test'}})
        return backend, state

    def test_successful_end_to_end(self):
        backend, state = self.run_graph()
        self.assertEqual(state['report']['status'], 'complete')
        self.assertEqual(backend.training_calls, ['reference', 'reproduction'])
        self.assertEqual([e[0] for e in backend.events],
                         ['planning', 'reference', 'reproduction', 'evaluation', 'alignment'])
        self.assertEqual(state['report']['metric_differences']['outcome'], 'numerical_match')
        self.assertTrue(state['alignment']['approved'])

    def test_protocol_validation_repair(self):
        backend = MockBackend()
        backend.plan_failures = 1
        _, state = self.run_graph(backend)
        self.assertEqual(state['stages']['planning']['repair_attempts'], 1)
        self.assertFalse(state['stages']['planning']['first_validation']['approved'])
        self.assertTrue(state['stages']['planning']['final_validation']['approved'])

    def test_readiness_final_disagreement_is_reported_without_rewriting_results(self):
        backend = MockBackend()
        rejected = {'approved': False, 'feedback': ['Architecture evidence insufficient'],
                    'rubric': {'mock': {'score': 2, 'rationale': 'Unsupported bias assumption'}}}
        with patch.object(backend, 'judge', return_value=rejected):
            _, state = self.run_graph(backend)
        report = state['report']
        self.assertEqual(report['status'], 'complete')
        self.assertTrue(report['metric_differences']['all_metrics_within_tolerance'])
        self.assertEqual(report['qualitative_alignment'], rejected)
        comparison = report['review_consistency']
        self.assertEqual(comparison['status'], 'differences')
        self.assertTrue(comparison['approval_changed'])
        self.assertEqual(comparison['rubric_changes']['mock']['readiness'], approved()['rubric']['mock'])
        self.assertEqual(comparison['rubric_changes']['mock']['final'], rejected['rubric']['mock'])
        self.assertEqual(len(backend.workers['reproduction'].requests), 1)
        with tempfile.TemporaryDirectory() as directory:
            write_report(directory, report)
            markdown = (Path(directory) / 'GRAPH-RESULTS.md').read_text()
            self.assertIn('Approval changed', markdown)
            self.assertIn('Changed rubric scores: mock', markdown)

    def test_review_comparison_handles_missing_reviews_and_score_only_changes(self):
        _, state = self.run_graph()
        self.assertEqual(state['report']['review_consistency']['status'], 'consistent')
        backend = MockBackend()
        changed = approved()
        changed['rubric']['mock']['score'] = 3
        with patch.object(backend, 'judge', return_value=changed):
            _, state = self.run_graph(backend)
        self.assertFalse(state['report']['review_consistency']['approval_changed'])
        self.assertEqual(state['report']['review_consistency']['status'], 'differences')
        backend = MockBackend()
        backend.plan_failures = 10
        _, state = self.run_graph(backend, Budgets(planning_repairs=0))
        self.assertEqual(state['report']['review_consistency']['status'], 'unavailable')

    def test_semantic_protocol_review_repair(self):
        backend = MockBackend()
        responses = [{'approved': False, 'feedback': ['Wrong architecture'], 'rubric': {}}, approved()]
        with patch.object(backend, 'review_protocol', side_effect=responses):
            _, state = self.run_graph(backend)
        self.assertEqual(state['stages']['planning']['attempts'], 2)

    def test_reference_and_reproduction_repairs(self):
        for mode in ('reference', 'reproduction'):
            with self.subTest(mode=mode):
                backend = MockBackend()
                backend.workers[mode].failures = 1
                _, state = self.run_graph(backend)
                self.assertEqual(state['report']['status'], 'complete')
                self.assertEqual(state['stages'][mode]['repair_attempts'], 1)
                self.assertEqual(backend.workers[mode].requests[1]['feedback'], ['Mock smoke test failed'])

    def test_worker_runtime_failure_repair(self):
        backend = MockBackend()
        worker = backend.workers['reference']
        real = worker.execute
        calls = []
        def execute(request):
            calls.append(request)
            if len(calls) == 1:
                raise RuntimeError('Worker exited unsuccessfully')
            return real(request)
        with patch.object(worker, 'execute', side_effect=execute):
            _, state = self.run_graph(backend)
        self.assertEqual(state['stages']['reference']['attempts'], 2)

    def test_missing_worker_artifact_is_repairable(self):
        backend = MockBackend()
        worker = backend.workers['reproduction']
        with patch.object(worker, 'execute', side_effect=[ValueError('Missing implementation.md'), 'mock://repaired']):
            _, state = self.run_graph(backend)
        self.assertEqual(state['report']['status'], 'complete')
        self.assertEqual(state['stages']['reproduction']['attempts'], 2)

    def test_budget_exhaustion_and_partial_report(self):
        backend = MockBackend()
        backend.workers['reproduction'].failures = 10
        _, state = self.run_graph(backend, Budgets(execution_repairs=1))
        self.assertEqual(len(backend.workers['reproduction'].requests), 2)
        self.assertEqual(state['failure']['category'], 'reproduction_execution')
        self.assertEqual(state['report']['status'], 'partial')
        self.assertIsNone(state['report']['reproduction_metrics'])
        self.assertEqual(state['report']['stages']['evaluation']['status'], 'not_started')

    def test_planning_exhaustion(self):
        backend = MockBackend()
        backend.plan_failures = 20
        _, state = self.run_graph(backend, Budgets(planning_repairs=0))
        self.assertEqual(backend.plan_calls, 1)
        self.assertEqual(state['failure']['category'], 'unsupported_paper')
        self.assertEqual(backend.workers['reference'].requests, [])

    def test_unrecoverable_failure_routing(self):
        backend = MockBackend()
        with patch.object(backend.workers['reference'], 'execute',
                          side_effect=PipelineError('infrastructure', 'Docker unavailable')):
            _, state = self.run_graph(backend)
        self.assertEqual(state['failure']['category'], 'infrastructure')
        self.assertEqual(backend.workers['reproduction'].requests, [])
        self.assertEqual(backend.events[-1][0], 'failure')

    def test_protocol_immutable_and_corruption_detected(self):
        backend, state = self.run_graph()
        protocol = thaw(state['protocol'])
        protocol['training']['max_epochs'] = 900
        self.assertNotEqual(protocol, thaw(state['protocol']))
        corrupted = dict(state['protocol'], canonical_json='{}')
        with self.assertRaises(PipelineError):
            thaw(corrupted)
        self.assertEqual(state['protocol'], backend.frozen)

    def test_protocol_changes_inside_services_do_not_change_frozen_state(self):
        backend = MockBackend()
        original = freeze(backend.validate_protocol(backend.protocol))
        real_train = backend.train
        def train(mode, artifact, protocol):
            protocol['training']['max_epochs'] = 900
            return real_train(mode, artifact, protocol)
        with patch.object(backend, 'train', side_effect=train):
            _, state = self.run_graph(backend)
        self.assertEqual(state['protocol'], original)

    def test_no_author_artifact_leakage_or_parent_state(self):
        state = initial_state()
        state.update(protocol=freeze(MockBackend().protocol),
                     artifacts={'reference': '/author/secret'},
                     stages={'reference': {'log': 'secret-history'}},
                     evaluation={'reference_metrics': 'secret-results'})
        request = worker_request(state)
        self.assertEqual(set(request), {'paper', 'dataset', 'protocol', 'agent', 'attempt', 'feedback'})
        self.assertNotIn('secret', json.dumps(request))
        backend, result = self.run_graph()
        a = backend.workers['reference'].requests[0]
        b = backend.workers['reproduction'].requests[0]
        a['feedback'].append('AUTHOR SECRET')
        a['protocol']['canonical_json'] = '{}'
        self.assertNotIn('AUTHOR SECRET', json.dumps(b))
        self.assertEqual(b['protocol'], result['protocol'])

    def test_reproduction_does_not_receive_reference_feedback(self):
        backend = MockBackend()
        backend.workers['reference'].failures = 1
        self.run_graph(backend)
        self.assertEqual(backend.workers['reproduction'].requests[0]['feedback'], [])

    def test_cold_start_repairs_receive_all_prior_feedback(self):
        backend = MockBackend()
        worker = backend.workers['reproduction']
        with patch.object(worker, 'validate', side_effect=[['Check timestamps'], ['Export predictions'], []]):
            _, state = self.run_graph(backend)
        self.assertEqual(state['report']['status'], 'complete')
        self.assertEqual(worker.requests[2]['feedback'], ['Check timestamps', 'Export predictions'])
        self.assertEqual(backend.workers['reference'].requests[0]['feedback'], [])

    def test_execution_factory_reused_in_both_modes(self):
        backend = MockBackend()
        for mode in backend.workers:
            graph = execution_graph(backend.worker(mode), mode, Budgets())
            self.assertEqual(set(graph.get_graph().nodes), {'__start__', 'execute', 'validate', 'exhausted', '__end__'})
            result = graph.invoke({'request': worker_request({**initial_state(), 'protocol': freeze(backend.protocol)})})
            self.assertEqual(result['attempts'], 1)

    def test_report_generation_deterministic(self):
        _, state = self.run_graph()
        report = make_report(state)
        self.assertEqual(report, make_report(copy.deepcopy(state)))
        with tempfile.TemporaryDirectory() as temp:
            write_report(temp, report)
            first = (Path(temp) / 'graph-report.json').read_bytes()
            write_report(temp, make_report(state))
            self.assertEqual(first, (Path(temp) / 'graph-report.json').read_bytes())

    def test_partial_evaluation_metrics_survive(self):
        backend = MockBackend()
        real = backend.evaluate
        def evaluate(mode, artifact, protocol):
            if mode == 'reproduction':
                raise ValueError('Invalid prediction shape')
            return real(mode, artifact, protocol)
        with patch.object(backend, 'evaluate', side_effect=evaluate):
            _, state = self.run_graph(backend)
        self.assertIsNotNone(state['report']['reference_metrics'])
        self.assertIsNone(state['report']['reproduction_metrics'])
        self.assertEqual(state['failure']['category'], 'evaluation')

    def test_final_judge_has_no_repair_edge(self):
        backend = MockBackend()
        with patch.object(backend, 'judge', return_value={'approved': False, 'feedback': ['Method mismatch'], 'rubric': {}}):
            _, state = self.run_graph(backend)
        self.assertEqual(len(backend.workers['reproduction'].requests), 1)
        self.assertFalse(state['report']['qualitative_alignment']['approved'])
        self.assertEqual(state['report']['status'], 'complete')

    def test_parent_checkpoint_has_no_private_worker_state(self):
        saver = InMemorySaver()
        backend, _ = self.run_graph(checkpointer=saver)
        snapshots = list(saver.list({'configurable': {'thread_id': 'test'}}))
        self.assertTrue(snapshots)
        for snapshot in snapshots:
            self.assertEqual(snapshot.config['configurable'].get('checkpoint_ns', ''), '')
            channels = snapshot.checkpoint['channel_values']
            self.assertNotIn('request', channels)
            self.assertNotIn('candidate', channels)

    def test_budget_validation(self):
        for value in (-1, True, 21, 1.5):
            with self.assertRaises(ValueError):
                Budgets(execution_repairs=value)


if __name__ == '__main__':
    unittest.main()
