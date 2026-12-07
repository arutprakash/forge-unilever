"""Host adapter contracts with Docker transport and model calls mocked."""
import json
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import langgraph
except ImportError:
    langgraph = None

if langgraph is not None:
    import pipeline
    from orchestration.docker_backend import (DockerWorker, DockerBackend, REVIEW_SCOPES,
                                               IMPLEMENTATION_REVIEW_POLICY, RUBRIC, argv)
    from orchestration.graphs import build_graph
    from orchestration.mock import MockBackend, approved, initial_state
    from orchestration.runner import run_graph
    from orchestration.state import Budgets, freeze
    import test_pipeline as legacy_tests


@unittest.skipIf(langgraph is None, 'Optional LangGraph dependency missing')
class DockerAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.inputs = self.root / 'inputs'
        self.inputs.mkdir()
        self.backend = MockBackend()
        self.protocol = pipeline.validate_protocol(self.backend.protocol)
        pipeline.save(self.inputs / 'protocol.json', self.protocol)
        self.worker = DockerWorker('reproduction', self.root / 'worker', self.inputs,
                                   'test-model', 60, 'login-volume', lambda w, p: approved())
        self.artifact = self.root / 'artifact'
        self.workspace = self.artifact / 'generated-code'
        self.workspace.mkdir(parents=True)
        (self.workspace / 'implementation.md').write_text('Method description')
        pipeline.save(self.workspace / 'training.json',
                      {'smoke_argv': ['python', 'train.py', '--smoke'], 'train_argv': ['python', 'train.py']})
        pipeline.save(self.workspace / 'replay.json', {'files': ['train.py', 'best.pt'],
            'commands': [{'model': m, 'argv': ['python', 'train.py', '--infer']} for m in self.protocol['models']]})

    def test_worker_execute_never_supplies_repo_or_parent_state(self):
        request = {'paper': 'paper', 'dataset': 'data', 'protocol': freeze(self.protocol),
                   'agent': 'test', 'attempt': 0, 'feedback': ['Shape invalid']}
        with patch.object(pipeline, 'run_stage', return_value=str(self.artifact)) as run:
            self.worker.execute(request)
        self.assertIsNone(run.call_args.args[3])
        self.assertTrue(run.call_args.kwargs['defer_evaluation'])
        self.assertIn('Shape invalid', run.call_args.kwargs['prompt_text'])
        self.assertIn('does not implement search', run.call_args.kwargs['prompt_text'])
        self.assertIn('save the chosen\nconfiguration with the checkpoint', run.call_args.kwargs['prompt_text'])
        self.assertIsNone(self.worker.repository)

    def test_training_and_smoke_have_only_neutral_mounts_and_no_network(self):
        commands = []
        def run(docker, command, **kwargs):
            commands.append(command)
            return SimpleNamespace(stdout='', returncode=0)
        info = {'HostConfig': {'NetworkMode': 'none'}, 'Mounts': [
            {'Type': 'bind', 'Destination': '/workspace'}, {'Type': 'bind', 'Destination': '/inputs'}]}
        with patch.object(pipeline.Docker, 'run', run), patch.object(pipeline.Docker, 'inspect', return_value=info):
            self.worker.command(str(self.artifact), ['python', 'train.py'], 'training')
        command = commands[0]
        self.assertEqual(command[command.index('--network') + 1], 'none')
        mounts = [command[i+1] for i, item in enumerate(command) if item == '--mount']
        self.assertEqual(len(mounts), 2)
        for forbidden in ('author', '/login', '/ipc', 'docker.sock'):
            self.assertNotIn(forbidden, ' '.join(mounts))

    def test_smoke_requires_new_finite_loss_and_valid_shape(self):
        def smoke(artifact, command, label):
            pipeline.save(self.workspace / 'smoke-results.json',
                {'loss': .2, 'prediction_shape': [2, self.protocol['horizon'], len(self.protocol['features'])]})
        with patch.object(self.worker, 'command', side_effect=smoke):
            self.assertEqual(self.worker.validate(str(self.artifact), self.protocol), [])
        # A previously written pass record cannot survive a no-op smoke command.
        with patch.object(self.worker, 'command'):
            with self.assertRaises(ValueError):
                self.worker.validate(str(self.artifact), self.protocol)
        for value in (float('nan'), float('inf'), True, None):
            with self.assertRaises(ValueError):
                self.worker.finite_loss({'loss': value}, 'loss')

    def test_argv_validation(self):
        for bad in (['bash', '-c', 'echo pass'], [], 'python train.py', ['python', 3]):
            with self.assertRaises(ValueError):
                argv(bad)

    def test_review_prompts_use_stage_specific_evidence_requirements(self):
        config = pipeline.load_config(pipeline.BASE / 'experiment.json')
        backend = DockerBackend(config, self.root, self.inputs, None, 'login',
                                pipeline.Docker(self.root / 'audit'), {}, Budgets())
        backend._paper = 'Paper fixture'
        prompts = []
        result = {'approved': True, 'feedback': [], 'rubric': {
            key: {'score': 4, 'rationale': 'Aligned'} for key in RUBRIC}}

        def run(docker, command, **kwargs):
            if kwargs.get('input_text'):
                prompts.append(kwargs['input_text'])
                Path(kwargs['log']).write_text('\n'.join(json.dumps(item) for item in [
                    {'type': 'item.completed', 'item': {'type': 'agent_message', 'text': json.dumps(result)}},
                    {'type': 'turn.completed'}]) + '\n')
            return SimpleNamespace(stdout='', returncode=0)

        def inspect(docker, name, filename):
            network = name.removesuffix('-judge') + '-net'
            return {'HostConfig': {'NetworkMode': network},
                    'Mounts': [{'Type': 'volume', 'Destination': '/login'}]}

        with patch.object(pipeline.Docker, 'run', run), patch.object(pipeline.Docker, 'inspect', inspect):
            for kind in REVIEW_SCOPES:
                self.assertTrue(backend.review_text(kind, {}, self.protocol)['approved'])
        for prompt, scope in zip(prompts, REVIEW_SCOPES.values()):
            self.assertIn(scope, prompt)
        self.assertIn('PRE-EXECUTION', prompts[0])
        self.assertIn('PRE-TRAINING', prompts[1])
        self.assertIn('Do not reject solely', prompts[1])
        self.assertIn('trusted Forge evaluator', prompts[1])
        self.assertIn('FINAL qualitative', prompts[2])
        self.assertNotIn(IMPLEMENTATION_REVIEW_POLICY, prompts[0])
        for prompt in prompts[1:]:
            self.assertIn(IMPLEMENTATION_REVIEW_POLICY, prompt)
            self.assertIn('Simplified parameter counts alone', prompt)
            self.assertIn('source file/symbol and paper section', prompt)
            self.assertIn('do not invent a requirement', prompt)
            self.assertIn('fixed value does not replace a required search', prompt)
            self.assertIn('Check this at readiness as well as final review', prompt)

    def test_design_worker_validation_errors_are_repaired(self):
        backend = MockBackend()
        with patch.object(backend, 'plan', side_effect=[ValueError('Malformed protocol'), backend.protocol]):
            state = build_graph(backend).invoke(initial_state())
        self.assertEqual(state['stages']['planning']['attempts'], 2)
        self.assertIn('Malformed protocol', state['stages']['planning']['first_validation']['feedback'])

    def test_production_runner_uses_real_graph_with_mocked_services(self):
        config = pipeline.load_config(pipeline.BASE / 'experiment.json')
        config.update(orchestrator='langgraph', output_root=str(self.root / 'runs'))
        login = self.root / 'login.json'
        pipeline.save(login, {'tokens': {'access_token': 'test-only'}, 'auth_mode': 'chatgpt'})
        def factory(config, root, inputs, model, login, docker, manifest, budgets):
            backend = MockBackend(root)
            for mode, worker in backend.workers.items():
                def execute(request, mode=mode, worker=worker):
                    worker.requests.append(request)
                    artifact = root / ('mock-' + mode)
                    artifact.mkdir()
                    return str(artifact)
                worker.execute = execute
            return backend
        with patch.object(pipeline, 'preflight', return_value={'ready': True}), \
             patch.object(pipeline, 'auth_path', return_value=login), \
             patch.object(pipeline.Docker, 'run', legacy_tests.Orchestration.fake_docker), \
             patch('orchestration.docker_backend.DockerBackend', side_effect=factory):
            root = pipeline.run_experiment(config, 'test-model', 'graph-test')
        self.assertEqual(json.loads((root / 'manifest.json').read_text())['status'], 'complete')
        self.assertTrue((root / 'benchmark.json').exists())
        self.assertTrue(pipeline.verify_run(root))

    def test_real_docker_backend_integration_with_mock_transport(self):
        config = pipeline.load_config(pipeline.BASE / 'experiment.json')
        manifest = {}
        docker = pipeline.Docker(self.root / 'audit')
        config['protocol'] = self.protocol
        (self.inputs / 'paper.pdf').write_bytes(b'fixture')
        (self.inputs / 'dataset.csv').write_bytes((pipeline.BASE.parent / 'datasets/ETTh1.csv').read_bytes())
        backend = DockerBackend(config, self.root, self.inputs, 'model', 'login', docker, manifest, Budgets())
        calls = []

        def stage(stage, directory, inputs, repo, model, timeout, prefix, login, **kwargs):
            calls.append(stage)
            directory.mkdir()
            workspace = directory / ('workspace' if stage == 'author' else 'generated-code')
            workspace.mkdir()
            (directory / 'results').mkdir()
            (workspace / 'implementation.md').write_text('Paper method')
            (workspace / 'train.py').write_text('print("fixture")')
            pipeline.save(workspace / 'training.json', {'smoke_argv': ['python', 'train.py', '--smoke'],
                                                       'train_argv': ['python', 'train.py']})
            pipeline.save(workspace / 'replay.json', {'files': ['train.py'], 'commands': [
                {'model': m, 'argv': ['python', 'train.py']} for m in self.protocol['models']]})
            if stage == 'author':
                self.assertIsNotNone(repo)
                pipeline.save(workspace / 'modifications.json', [])
            else:
                self.assertIsNone(repo)
            return str(directory)

        def command(worker, artifact, command, label):
            workspace = worker.workspace(artifact)
            if label == 'smoke':
                pipeline.save(workspace / 'smoke-results.json', {'loss': .2,
                    'prediction_shape': [2, self.protocol['horizon'], len(self.protocol['features'])]})
            else:
                calls.append('train-' + worker.mode)
                pipeline.save(workspace / 'training-results.json', {'final_loss': .1})

        def fetch(config, repo, docker):
            repo.mkdir()
            return 'a' * 40

        def evaluate(stage, artifact, inputs, prefix):
            mode = 'reference' if stage == 'author' else 'reproduction'
            metrics = self.backend.evaluate(mode, artifact, self.protocol)
            metrics['protocol_sha256'] = hashlib.sha256(json.dumps(json.loads((inputs / 'protocol.json').read_text()), sort_keys=True).encode()).hexdigest()
            pipeline.save(artifact / 'results/metrics.json', metrics)
            snapshot = artifact / 'replay-source'
            snapshot.mkdir()
            pipeline.save(snapshot / 'replay.json', {'files': ['train.py']})
            output = artifact / 'replay/output'
            output.mkdir(parents=True)
            pipeline.save(output / 'execution.json', [
                {'model': model, 'exit_code': 0} for model in self.protocol['models']
            ])
            return metrics

        def training(stage, artifact, inputs, argv, timeout):
            worker = backend.workers['reference' if stage == 'author' else 'reproduction']
            command(worker, artifact, argv, 'training')

        with patch.object(pipeline, 'training_command', side_effect=training), \
             patch.object(pipeline, 'run_stage', side_effect=stage), \
             patch.object(pipeline, 'fetch_author', side_effect=fetch), \
             patch.object(pipeline, 'evaluate_stage', side_effect=evaluate), \
             patch.object(DockerWorker, 'command', command), \
             patch.object(backend, 'review_text', return_value=approved()) as review:
            state = build_graph(backend).invoke(initial_state())
        self.assertEqual(state['report']['status'], 'complete', state.get('failure'))
        self.assertEqual(calls, ['author', 'paper-only'] + ['train-reference'] * 3 + ['train-reproduction'] * 3)
        self.assertEqual(manifest['author_commit'], 'a' * 40)
        self.assertEqual(state['report']['execution_details']['reference_modifications'], [])
        kind, evidence, _ = review.call_args.args
        self.assertEqual(kind, 'final implementation alignment')
        self.assertEqual([row['seed'] for row in evidence['forge_execution']['seed_runs']],
                         self.protocol['seeds'])

    def test_preflight_failure_still_writes_graph_partial_report(self):
        config = pipeline.load_config(pipeline.BASE / 'experiment.json')
        config.update(orchestrator='langgraph', output_root=str(self.root / 'runs'))
        with patch.object(pipeline, 'preflight', return_value={'ready': False}):
            with self.assertRaises(RuntimeError):
                pipeline.run_experiment(config, None, 'failed-setup')
        report = json.loads((self.root / 'runs/failed-setup/graph-report.json').read_text())
        self.assertEqual(report['failure']['category'], 'infrastructure')
        self.assertEqual(report['status'], 'partial')


if __name__ == '__main__':
    unittest.main()
