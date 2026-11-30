"""Shared-seed execution and averaging contracts, without Docker/model calls."""
import copy
import json
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pipeline as p
from benchmark import average_runs, score
from configuration import validate_protocol


class SeedTests(unittest.TestCase):
    def setUp(self):
        self.protocol = validate_protocol(json.loads((p.BASE / 'experiment.json').read_text())['protocol'])
        self.seeds = [42, 43, 44]
        self.policy = json.loads((p.BASE / 'benchmark-policy.json').read_text())

    def runs(self):
        return [{'seed': seed, 'metrics': {
            'protocol_sha256': str(seed), 'dataset_sha256': 'data',
            'prediction_shape': [2, 1, 1], 'replay_verified': True,
            'results': [{'model': 'M', 'mse': index + 1., 'mae': (index + 1.) / 2}]}}
            for index, seed in enumerate(self.seeds)]

    def test_defaults_and_custom_shared_seeds(self):
        self.assertEqual(self.protocol['seeds'], self.seeds)
        for bad in ([42] * 3, [42, 43], [42, 43, True],
                    [42, 43, -1], [42, 43, 2**32], [1, 2, 3]):
            with self.subTest(seeds=bad), self.assertRaisesRegex(ValueError, 'seeds'):
                validate_protocol({**self.protocol, 'seeds': bad})
        custom = [9, 2, 18]
        self.assertEqual(validate_protocol({**self.protocol, 'seed': 9, 'seeds': custom})['seeds'], custom)

    def test_arithmetic_mean_and_complete_pairing(self):
        runs = self.runs()
        metrics = average_runs(runs, self.seeds, 'base')
        self.assertEqual(metrics['results'], [{'model': 'M', 'mse': 2., 'mae': 1.}])
        self.assertEqual(metrics['per_seed'], runs)
        stages = {stage: {'status': 'evaluated'} for stage in ('author', 'paper-only')}
        self.assertEqual(score(metrics, metrics, self.policy, stages)['seeds'], self.seeds)
        altered = copy.deepcopy(metrics)
        altered['results'][0]['mse'] = 0
        with self.assertRaisesRegex(ValueError, 'Aggregate'):
            score(metrics, altered, self.policy, stages)
        altered = copy.deepcopy(metrics)
        altered['seeds'] = self.seeds[::-1]
        with self.assertRaisesRegex(ValueError, 'same three'):
            score(metrics, altered, self.policy, stages)
        altered = copy.deepcopy(metrics)
        altered['per_seed'][1]['metrics']['protocol_sha256'] = 'other'
        with self.assertRaisesRegex(ValueError, 'seed-run protocol'):
            score(metrics, altered, self.policy, stages)

    def test_rejects_missing_unreplayed_or_incompatible_runs(self):
        with self.assertRaises(ValueError):
            average_runs(self.runs()[:-1], self.seeds, 'base')
        for field, value in [('replay_verified', False), ('dataset_sha256', 'other'),
                             ('prediction_shape', [3, 1, 1])]:
            runs = self.runs()
            runs[2]['metrics'][field] = value
            with self.assertRaises(ValueError):
                average_runs(runs, self.seeds, 'base')
        for value in (float('nan'), -1, True):
            runs = self.runs()
            runs[0]['metrics']['results'][0]['mse'] = value
            with self.assertRaises(ValueError):
                average_runs(runs, self.seeds, 'base')

    def test_both_stages_train_fresh_and_replay_each_seed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = root / 'inputs'
            inputs.mkdir()
            p.save(inputs / 'protocol.json', self.protocol)
            for name in ('paper.pdf', 'dataset.csv'):
                (inputs / name).write_text('fixture')
            seen = {}
            outputs = []
            for stage, workspace_name in [('author', 'workspace'), ('paper-only', 'generated-code')]:
                directory = root / stage
                source = directory / workspace_name
                source.mkdir(parents=True)
                (source / 'train.py').write_text('fixture')
                p.save(source / 'training.json', {'smoke_argv': ['python', 'train.py', '--smoke'],
                                                 'train_argv': ['python', 'train.py']})
                calls = []
                def train(stage, run, seeded_inputs, argv, timeout):
                    active = json.loads((seeded_inputs / 'protocol.json').read_text())
                    calls.append(active['seed'])
                    self.assertEqual(active, {**self.protocol, 'seed': active['seed']})
                    workspace = run / workspace_name
                    self.assertFalse((workspace / 'best.pt').exists())
                    (workspace / 'best.pt').write_text(str(active['seed']))
                    p.save(workspace / 'training-results.json', {'final_loss': .1})
                with patch.object(p, 'training_command', side_effect=train):
                    p.train_repetitions(stage, directory, inputs, 60)
                seen[stage] = calls
                replayed = []
                def evaluate(stage, run, seeded_inputs, prefix):
                    seed = json.loads((seeded_inputs / 'protocol.json').read_text())['seed']
                    replayed.append(seed)
                    metrics = copy.deepcopy(self.runs()[self.seeds.index(seed)]['metrics'])
                    metrics['protocol_sha256'] = hashlib.sha256(json.dumps(json.loads((seeded_inputs / 'protocol.json').read_text()), sort_keys=True).encode()).hexdigest()
                    return metrics
                with patch.object(p, 'evaluate_stage', side_effect=evaluate):
                    result = p.evaluate_repetitions(stage, directory, inputs)
                self.assertEqual(replayed, self.seeds)
                self.assertEqual(result['results'][0]['mse'], 2.)
                self.assertEqual(json.loads((directory / 'results/metrics.json').read_text()), result)
                outputs.append(result)
                self.assertFalse((source / 'best.pt').exists())
            self.assertEqual(seen, {'author': self.seeds, 'paper-only': self.seeds})
            self.assertEqual(outputs[0], outputs[1])
            self.assertEqual(json.loads((inputs / 'protocol.json').read_text()), self.protocol)

    def test_protocol_hash_matches_real_evaluator(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest('NumPy required for evaluator integration')
        import importlib.util
        from datetime import datetime, timedelta
        spec = importlib.util.spec_from_file_location('seed_evaluator', p.BASE / 'docker/evaluate.py')
        evaluator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(evaluator)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = root / 'inputs'
            inputs.mkdir()
            protocol = {**self.protocol, 'features': ['x'], 'models': ['M'],
                        'lookback': 3, 'horizon': 2,
                        'split': {'train_end': 10, 'validation_end': 15, 'test_end': 21}}
            p.save(inputs / 'protocol.json', protocol)
            start = datetime(2020, 1, 1)
            dataset = inputs / 'dataset.csv'
            dataset.write_text('date,x\n' + ''.join(
                f'{start + timedelta(hours=i)},{i}\n' for i in range(21)))
            for seed in self.seeds:
                run = root / 'stage/seed-runs' / f'seed-{seed}'
                (run / 'inputs').mkdir(parents=True)
                p.save(run / 'inputs/protocol.json', {**protocol, 'seed': seed})
                (run / 'generated-code/output').mkdir(parents=True)
                (run / 'results').mkdir()
                np.save(run / 'generated-code/output/M.npy', np.zeros((5, 2, 1)))
            def evaluate(stage, run, seeded_inputs, prefix):
                active = json.loads((seeded_inputs / 'protocol.json').read_text())
                return evaluator.evaluate(dataset, active, run / 'generated-code',
                                          run / 'results', run / 'generated-code')
            with patch.object(p, 'evaluate_stage', side_effect=evaluate):
                result = p.evaluate_repetitions('paper-only', root / 'stage', inputs)
            expected = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
            self.assertEqual(result['protocol_sha256'], expected)
            self.assertEqual(result['run_count'], 3)

    def test_training_failure_stops_without_an_average(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = directory / 'generated-code'
            source.mkdir()
            inputs = directory / 'inputs'
            inputs.mkdir()
            p.save(inputs / 'protocol.json', self.protocol)
            for name in ('paper.pdf', 'dataset.csv'):
                (inputs / name).write_text('fixture')
            p.save(source / 'training.json', {'smoke_argv': ['python', 'train.py', '--smoke'],
                                             'train_argv': ['python', 'train.py']})
            with patch.object(p, 'training_command', side_effect=RuntimeError('failed seed')):
                with self.assertRaisesRegex(RuntimeError, 'failed seed'):
                    p.train_repetitions('paper-only', directory, inputs, 60)
            self.assertFalse((directory / 'results/metrics.json').exists())

    def test_training_container_has_active_seed_and_only_neutral_mounts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            p.save(root / 'protocol.json', {'seed': 45})
            info = {'HostConfig': {'NetworkMode': 'none'}, 'Mounts': [
                {'Type': 'bind', 'Destination': '/workspace'}, {'Type': 'bind', 'Destination': '/inputs'}]}
            with patch.object(p.Docker, 'run', return_value=SimpleNamespace(returncode=0)) as run, \
                 patch.object(p.Docker, 'inspect', return_value=info):
                p.training_command('paper-only', root, root, ['python', 'train.py'], 60)
            command = run.call_args_list[0].args[0]
            self.assertIn('PYTHONHASHSEED=45', command)
            mounts = [command[i+1] for i, x in enumerate(command) if x == '--mount']
            self.assertEqual(len(mounts), 2)
            self.assertIn('readonly', mounts[1])
            self.assertEqual(command[command.index('--network') + 1], 'none')


if __name__ == '__main__':
    unittest.main()
