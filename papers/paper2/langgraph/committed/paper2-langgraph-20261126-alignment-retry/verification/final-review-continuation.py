"""Audited final-review continuation; never mutates the sealed source run."""
import copy
import json
from pathlib import Path
import shutil
import sys
import time
import uuid

sys.path.insert(0, str(Path.cwd() / 'reproduction'))
import pipeline as p
from audit import seal_run, verify_run
from orchestration.docker_backend import DockerBackend
from orchestration.reporting import make_report, write_report
from orchestration.state import Budgets, PipelineError, freeze

source = (Path.cwd() / 'papers/paper2/langgraph/runs/paper2-langgraph-20261126-selection-review').resolve()
root = source.with_name('paper2-langgraph-20261126-alignment-retry')
verified = verify_run(source)
prior = json.loads((source / 'graph-report.json').read_text())
assert prior['failure']['stage'] == 'alignment'
assert prior['failure']['category'] == 'infrastructure'
assert prior['metric_differences']['all_metrics_within_tolerance']
manifest = json.loads((source / 'manifest.json').read_text())
config = manifest['config']
protocol = json.loads((source / 'inputs/protocol.json').read_text())
assert freeze(protocol)['identifier'] == prior['protocol_id']
root.mkdir(exist_ok=False)
shutil.copyfile(__file__, root / 'continuation.py')
docker = p.Docker(root / 'audit')
for name, item in manifest['images'].items():
    p.IMAGES[name] = item['tag']
provenance = {'kind': 'final_review_continuation', 'source_run': str(source),
              'source_verification': verified, 'inherited_stages': ['planning', 'reference', 'reproduction', 'evaluation'],
              'reason': 'Final reviewer service failed because selected model was at capacity; no retraining.'}
p.save(root / 'provenance.json', provenance)
login_volume = 'forge-login-' + uuid.uuid4().hex[:12]
try:
    docker.run(['docker', 'volume', 'create', login_volume])
    docker.run(p.hardened(login_volume + '-permissions', user='0:0') + ['--rm']
               + p.mount(login_volume, '/login', volume=True)
               + [p.IMAGES['runtime'], 'python', '-c', 'import os; os.chmod("/login",0o1777)'])
    bootstrap = ('from pathlib import Path; import shutil,os; Path("/login/cache").mkdir(mode=0o700); '
                 'shutil.copyfile("/run/login.json","/login/cache/auth.json"); os.chmod("/login/cache/auth.json",0o600)')
    docker.run(p.hardened(login_volume + '-bootstrap') + ['--rm']
               + p.mount(p.auth_path().resolve(), '/run/login.json', True)
               + p.mount(login_volume, '/login', volume=True)
               + [p.IMAGES['runtime'], 'python', '-c', bootstrap])
    backend = DockerBackend(config, root, source / 'inputs', manifest['model_requested'],
                            login_volume, docker, {}, Budgets(stage_timeout_seconds=300))
    started = time.monotonic()
    alignment = backend.judge(prior['artifacts']['reproduction'], protocol)
    stages = copy.deepcopy(prior['stages'])
    stages['alignment'] = {'status': 'complete', 'elapsed_seconds': time.monotonic() - started}
    state = {'paper_id': prior['paper_id'], 'agent': prior['agent_id'], 'protocol': freeze(protocol),
             'stages': stages, 'artifacts': prior['artifacts'], 'alignment': alignment,
             'evaluation': {'metrics': {'reference': prior['reference_metrics'], 'reproduction': prior['reproduction_metrics']},
                            'comparison': prior['metric_differences']}}
    details = copy.deepcopy(prior['execution_details'])
    details['final_review_continuation'] = provenance
    report = make_report(state, details)
    write_report(root, report)
    assert verify_run(source) == verified
    docker.journal.emit('continuation_completed', approved=alignment['approved'], source_seal=verified['seal_sha256'])
    print(json.dumps({'report': str(root / 'graph-report.json'), 'approved': alignment['approved'],
                      'review_consistency': report['review_consistency']}, indent=2), flush=True)
finally:
    docker.run(['docker', 'volume', 'rm', login_volume], check=False)
    print('Continuation seal:', seal_run(root), flush=True)
