"""Trusted Docker services. Nothing executes on import; no agent receives host access."""
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import selectors
import shutil
import subprocess
import time
import uuid

from audit import sha256, seal_run
from pipeline import (BASE as LEGACY, Docker, IMAGES, auth_path, build, configure_images,
                      file_inventory, hardened, mount, preflight, save)
from .contracts import safe_file, read_json, identity

BASE = Path(__file__).resolve().parent


def inventory(root):
    return file_inventory(Path(root))


def snapshot(source, destination, files):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    for name in files:
        p = safe_file(source, name)
        if p.stat().st_size > 512 * 1024 * 1024:
            raise ValueError('Artifact exceeds snapshot limit')
        if p.suffix not in ('.py', '.json', '.txt', '.toml', '.pt', '.pth', '.npz', '.pkl', '.joblib'):
            raise ValueError('Unsupported snapshot artifact')
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, target)
    return inventory(destination)


def profile_csv(source):
    """Only headers/count/interval metadata go to planning; no test values."""
    with Path(source).open(newline='') as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames
        count = 0
        first_dates = []
        for row in reader:
            count += 1
            if len(first_dates) < 2:
                first_dates.append(row.get('date'))
    return {'columns': headers, 'rows': count, 'first_training_timestamps': first_dates,
            'default_split': {'train_end': int(count*.6), 'validation_end':int(count*.8), 'test_end':count},
            'note':'No test values or full-data distribution statistics are provided.'}


def development_csv(source, destination, end):
    with Path(source).open(newline='') as inp, Path(destination).open('w', newline='') as out:
        reader = csv.DictReader(inp)
        writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
        writer.writeheader()
        count = 0
        for i, row in enumerate(reader):
            if i >= end:
                break
            writer.writerow(row)
            count += 1
    if count != end:
        raise ValueError('Development data is shorter than validation boundary')


class Services:
    def __init__(self, root, config, model, budgets):
        self.root, self.config, self.model, self.budgets = Path(root), config, model, budgets
        self.docker = Docker(self.root/'audit')
        self.login = None
        self.ready = False

    def ensure(self):
        if self.ready:
            return
        if not preflight()['ready']:
            raise RuntimeError('Docker and file-backed Codex ChatGPT login required')
        auth = read_json(auth_path())
        if not auth.get('tokens') or auth.get('auth_mode') not in (None, 'chatgpt'):
            raise RuntimeError('This engine uses the authorized ChatGPT login, not an API key')
        del auth
        image_record=self.root/'images.json'
        if image_record.exists():
            images=read_json(image_record)
            if set(images)!=set(IMAGES):raise ValueError('Invalid recorded image inventory')
            for key,image_id in images.items():
                result=self.docker.run(['docker','image','inspect',image_id],check=False)
                if result.returncode or json.loads(result.stdout)[0]['Id']!=image_id:
                    raise ValueError('Recorded runtime image unavailable; restore the original image before resuming')
        else:
            configure_images(self.config)
            if any(self.docker.run(['docker','image','inspect',tag],check=False).returncode for tag in IMAGES.values()):
                build(self.config,self.docker)
            images={key:json.loads(self.docker.run(['docker','image','inspect',tag]).stdout)[0]['Id']
                    for key,tag in IMAGES.items()}
            save(image_record,images)
        # Tags are mutable and can be rebuilt by another run. Launch by immutable
        # recorded ID for this service's entire lifetime, including resume.
        IMAGES.update(images)
        self.login = 'forge-lg-login-'+uuid.uuid4().hex[:12]
        d = self.docker
        d.run(['docker','volume','create',self.login])
        d.run(hardened(self.login+'-permissions', user='0:0')+['--rm']+mount(self.login,'/login',volume=True)+
              [IMAGES['runtime'],'python','-c','import os; os.chmod("/login",0o1777)'])
        script = ('from pathlib import Path; import shutil,os; Path("/login/cache").mkdir(mode=0o700); '
                  'shutil.copyfile("/run/login.json","/login/cache/auth.json"); os.chmod("/login/cache/auth.json",0o600)')
        d.run(hardened(self.login+'-bootstrap')+['--rm']+mount(auth_path().resolve(),'/run/login.json',True)+
              mount(self.login,'/login',volume=True)+[IMAGES['runtime'],'python','-c',script])
        self.ready = True

    def close(self):
        if self.login:
            self.docker.run(['docker','volume','rm',self.login], check=False)
            self.login = None

    def agent(self, key, prompt, inputs, review_paths=None, previous=None):
        """Explicit mount builder; no graph state or sibling data enters context."""
        self.ensure()
        folder = self.root/'agents'/key
        signature = identity({'prompt':prompt,'inputs':inventory(inputs),
                              'review':{k:inventory(v) for k,v in (review_paths or {}).items()},
                              'previous':inventory(previous) if previous else None})
        marker = folder/'complete.json'
        if marker.exists():
            m = read_json(marker)
            if m['signature'] != signature or m['outputs'] != inventory(folder/'workspace'):
                raise ValueError('Completed agent artifacts changed; resume refused')
            return folder/'workspace'
        if folder.exists():
            # An interrupted session is not restarted from arbitrary partial files.
            # Preserve it and start a fresh, bounded tool session at the same node.
            folder.rename(folder.with_name(folder.name+'-interrupted-'+uuid.uuid4().hex[:6]))
        spent_seconds=0.0
        spent_calls=0
        for old in folder.parent.glob(folder.name+'-interrupted-*'):
            record=old/'invocation.json'
            if record.exists():
                value=read_json(record)
                spent_seconds+=max(0,(value.get('finished',time.time())-value['started']))
            tool_log=old/'controller-audit/tool-calls.jsonl'
            if tool_log.exists():
                spent_calls+=sum(json.loads(line).get('event')=='tool_started' for line in tool_log.read_text().splitlines())
        remaining_seconds=self.budgets['agent_seconds']-spent_seconds
        remaining_calls=self.budgets['tool_calls']-spent_calls
        if remaining_seconds<=0 or remaining_calls<=0:
            raise RuntimeError('Agent resume budget exhausted; create a separately recorded new attempt')
        folder.mkdir(parents=True)
        save(folder/'invocation.json',{'started':time.time()})
        workspace = folder/'workspace'; workspace.mkdir()
        if previous:
            for name in inventory(previous):
                if name.endswith(('.py','.json','.md','.txt','.toml')) and not name.startswith(('output/','checkpoints/')):
                    dest = workspace/name; dest.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(safe_file(previous,name),dest)
        d = Docker(folder/'audit')
        audit = folder/'controller-audit'; audit.mkdir()
        (folder/'prompt.md').write_text(prompt)
        prefix = 'forge-lg-'+uuid.uuid4().hex[:10]
        net, ipc = prefix+'-net',prefix+'-ipc'
        proxy, worker, driver = prefix+'-proxy',prefix+'-worker',prefix+'-driver'
        try:
            d.run(['docker','network','create','--internal',net])
            if not json.loads(d.run(['docker','network','inspect',net]).stdout)[0]['Internal']:
                raise RuntimeError('Internal network required')
            d.run(['docker','volume','create',ipc])
            d.run(hardened(prefix+'-init',user='0:0')+['--rm']+mount(ipc,'/ipc',volume=True)+
                  [IMAGES['runtime'],'python','-c','import os; os.chmod("/ipc",0o777)'])
            d.run(hardened(proxy,net)+['-d',IMAGES['proxy']])
            d.run(['docker','network','connect','bridge',proxy])
            cmd = hardened(worker)+mount(workspace,'/workspace')+mount(inputs,'/inputs',True)+mount(ipc,'/ipc',volume=True)
            for target, source in (review_paths or {}).items():
                if target not in ('/review','/author-repo','/evidence'):
                    raise ValueError('Unexpected agent attachment')
                cmd += mount(source,target,True)
            d.run(cmd+['-d',IMAGES['runtime'],'python','/opt/pipeline/worker.py'])
            info = d.inspect(worker,'worker-inspect.json')
            expected = {'/workspace':True,'/inputs':False,'/ipc':True,**{k:False for k in (review_paths or {})}}
            actual = {m['Destination']:m['RW'] for m in info['Mounts'] if m['Type'] in ('bind','volume')}
            if actual != expected or info['HostConfig']['NetworkMode'] != 'none' or not info['HostConfig']['ReadonlyRootfs']:
                raise RuntimeError('Worker isolation mismatch')
            deadline = time.monotonic()+30
            while d.run(['docker','exec',worker,'test','-S','/ipc/worker.sock'],check=False).returncode:
                if time.monotonic()>deadline:
                    raise RuntimeError('Worker socket unavailable')
                time.sleep(.5)
            cmd = hardened(driver,net)+mount(ipc,'/ipc',True,volume=True)+mount(self.login,'/login',volume=True)
            cmd += mount(audit,'/audit')+mount(BASE,'/engine',True)
            for env in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy'):
                cmd += ['-e',f'{env}=http://{proxy}:3128']
            cmd += ['-e',f'FORGE_MAX_TOOL_CALLS={remaining_calls}', '--entrypoint','python3','-i',
                    IMAGES['controller'],'/engine/controller.py']+([self.model] if self.model else [])
            print(f'langgraph agent {key}: {folder}',flush=True)
            d.run(cmd,input_text=prompt,log=folder/'transcript.jsonl',timeout=remaining_seconds)
            d.run(['docker','stop','--time','2',worker])
            save(marker,{'signature':signature,'outputs':inventory(workspace)})
            self.docker.journal.emit('agent_complete',key=key,prompt_hash=sha256(folder/'prompt.md'),outputs=inventory(workspace))
            return workspace
        finally:
            invocation=folder/'invocation.json'
            if invocation.exists():
                value=read_json(invocation);value['finished']=time.time();save(invocation,value)
            d.run(['docker','logs',proxy],log=folder/'egress.log',check=False)
            for name in (driver,worker,proxy):
                d.run(['docker','rm','-f',name],check=False)
            d.run(['docker','network','rm',net],check=False)
            d.run(['docker','volume','rm',ipc],check=False)

    def paper_pages(self):
        """Extract evidence with trusted runtime code, not candidate/agent text."""
        source=self.root/'inputs/paper.pdf';target=self.root/'paper-evidence.json'
        if target.exists():
            record=read_json(target)
            if record['pdf_sha256']!=sha256(source):raise ValueError('Paper evidence input changed')
            return record['pages']
        self.ensure()
        code=('import json; from pypdf import PdfReader; '
              'print(json.dumps([page.extract_text() or "" for page in PdfReader("/inputs/paper.pdf").pages]))')
        name='forge-lg-paper-'+uuid.uuid4().hex[:10]
        try:
            result=self.docker.run(hardened(name)+['--rm']+mount(self.root/'inputs','/inputs',True)+
                                   [IMAGES['runtime'],'python','-c',code],timeout=120)
        finally:
            self.docker.run(['docker','rm','-f',name],check=False)
        if len(result.stdout.encode())>1_500_000:raise ValueError('Paper text exceeds evidence budget')
        pages=json.loads(result.stdout)
        if not isinstance(pages,list) or not all(isinstance(page,str) for page in pages):
            raise ValueError('Invalid extracted paper evidence')
        save(target,{'pdf_sha256':sha256(source),'pages':pages})
        return pages

    def fetch(self):
        self.ensure()
        repo = self.root/'reference-repo'
        marker = self.root/'reference-commit.json'
        if marker.exists():
            data = read_json(marker)
            if data['inventory'] != inventory(repo):
                raise ValueError('Pinned checkout changed')
            return repo,data['commit']
        if repo.exists():
            repo.rename(repo.with_name('interrupted-repo-'+uuid.uuid4().hex[:6]))
        repo.mkdir()
        a = self.config['author']
        script = ('import subprocess,sys; u,r=sys.argv[1:]; g=["git","-c","safe.directory=/repo","-C","/repo"]; '
                  'subprocess.run(g+["init"],check=True,stdout=sys.stderr); '
                  'subprocess.run(g+["fetch","--depth","1",u,r],check=True,stdout=sys.stderr); '
                  'subprocess.run(g+["checkout","--detach","FETCH_HEAD"],check=True,stdout=sys.stderr); '
                  'print(subprocess.check_output(g+["rev-parse","HEAD"],text=True).strip())')
        command = hardened('forge-lg-fetch-'+uuid.uuid4().hex[:10],'bridge')+['--rm']+mount(repo,'/repo')
        command += ['-e','GIT_TERMINAL_PROMPT=0',IMAGES['runtime'],'python','-c',script,a['url'],a['ref']]
        result = self.docker.run(command,timeout=600)
        commit = result.stdout.strip()
        if len(commit)!=40 or any(c not in '0123456789abcdef' for c in commit):
            raise ValueError('Invalid pinned commit')
        save(marker,{'commit':commit,'inventory':inventory(repo)})
        return repo,commit

    def train(self, branch, locked, blueprint, inputs, attempt, seed):
        self.ensure()
        folder = self.root/'branches'/branch/f'training-{attempt}'/f'seed-{seed}'
        marker = folder/'complete.json'
        signature = identity({'source':inventory(locked),'blueprint':blueprint,'inputs':inventory(inputs)})
        if marker.exists():
            m = read_json(marker)
            if m['signature']!=signature or m['outputs']!=inventory(folder/'workspace'):
                raise ValueError('Training artifacts changed')
            return folder/'workspace'
        if folder.exists():
            folder.rename(folder.with_name(folder.name+'-interrupted-'+uuid.uuid4().hex[:6]))
        folder.mkdir(parents=True)
        save(folder/'active-protocol.json', read_json(inputs/'protocol.json'))
        workspace = folder/'workspace'
        snapshot(locked,workspace,blueprint['source_files'])
        original = inventory(workspace)
        d = Docker(folder/'audit')
        for index,row in enumerate(blueprint['train_commands']):
            name='forge-lg-train-'+uuid.uuid4().hex[:10]
            cmd = hardened(name)+['--rm', '-e', f'PYTHONHASHSEED={seed}']+mount(workspace,'/workspace')+mount(inputs,'/inputs',True)
            try:
                d.run(cmd+[IMAGES['runtime']]+row['argv'],log=folder/f'{index}-training.log',timeout=self.budgets['training_seconds'])
            finally:
                d.run(['docker','rm','-f',name],check=False)
        for name, expected in original.items():
            if inventory(workspace).get(name)!=expected:
                raise ValueError('Locked source changed during training')
        for name in blueprint['inference_files']:
            safe_file(workspace,name)
        snapshot(workspace,folder/'inference-source',blueprint['inference_files'])
        save(marker,{'signature':signature,'outputs':inventory(workspace)})
        return workspace

    def stream_inference(self, snapshot_path, entry, windows, destination):
        """Only one chronological window is sent before its output is committed.

        Predictor has no CSV, target array, future-window file or host credentials.
        Persistent model state may retain earlier inputs, never later ones.
        """
        import numpy as np
        self.ensure()
        destination = Path(destination)
        name = 'forge-lg-inference-'+uuid.uuid4().hex[:10]
        cmd = hardened(name)+['--rm','-i']+mount(snapshot_path,'/workspace',True)
        cmd += [IMAGES['runtime']]+entry['argv']
        self.docker.journal.emit('stream_started',model=entry['model'],argv=cmd)
        stderr = destination.with_suffix('.stderr.log')
        arrays=[]
        started=time.monotonic()
        with stderr.open('w') as errors:
            process = subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=errors,bufsize=0)
            os.set_blocking(process.stdin.fileno(),False)
            os.set_blocking(process.stdout.fileno(),False)
            selector=selectors.DefaultSelector();selector.register(process.stdout,selectors.EVENT_READ)
            writer=selectors.DefaultSelector();writer.register(process.stdin,selectors.EVENT_WRITE)
            try:
                for window, shape in windows:
                    if time.monotonic()-started > self.budgets['inference_seconds']:
                        raise TimeoutError('Inference stage wall-time budget exhausted')
                    deadline=min(started+self.budgets['inference_seconds'],time.monotonic()+self.budgets['window_seconds'])
                    payload=memoryview((json.dumps({'model':entry['model'],'window':window.tolist()})+'\n').encode())
                    while payload:
                        remaining=deadline-time.monotonic()
                        if remaining<=0 or not writer.select(remaining):
                            raise TimeoutError('Predictor did not consume the current input window')
                        try:sent=os.write(process.stdin.fileno(),payload[:65536])
                        except BlockingIOError:continue
                        if not sent:raise ValueError('Predictor stdin closed')
                        payload=payload[sent:]
                    buffer=bytearray()
                    while not buffer.endswith(b'\n'):
                        remaining=deadline-time.monotonic()
                        if remaining<=0 or not selector.select(remaining):
                            raise TimeoutError('Prediction response timeout')
                        chunk=os.read(process.stdout.fileno(),65536)
                        if not chunk:raise ValueError('Predictor exited before responding')
                        buffer.extend(chunk)
                        if len(buffer)>16*1024*1024 or b'\n' in buffer[:-1]:
                            raise ValueError('Oversized or unsolicited inference response')
                    value=json.loads(buffer)
                    if set(value)!={'prediction'}:
                        raise ValueError('Predictor must emit prediction only')
                    prediction=np.asarray(value['prediction'],dtype=np.float64)
                    if prediction.shape!=shape or not np.isfinite(prediction).all():
                        raise ValueError('Invalid inference response shape/values')
                    arrays.append(prediction)
                process.stdin.close()
                process.wait(timeout=30)
                extra=os.read(process.stdout.fileno(),1) if selector.select(0) else b''
                if process.returncode or extra:
                    raise ValueError('Predictor exit error or unsolicited output')
            finally:
                selector.close();writer.close()
                self.docker.run(['docker','rm','-f',name],check=False)
                if process.poll() is None:
                    process.kill();process.wait()
        np.save(destination,np.stack(arrays),allow_pickle=False)
        self.docker.journal.emit('stream_complete',model=entry['model'],windows=len(arrays),predictions_sha256=sha256(destination))

    def text_agent(self, key, prompt):
        """Tool-free judge/report session: no data/source mounts or MCP socket."""
        from suites import answer
        self.ensure()
        folder = self.root/'text-agents'/key
        signature = identity({'prompt':prompt,'model':self.model})
        marker=folder/'complete.json'
        if marker.exists():
            value=read_json(marker)
            if value['signature']!=signature or sha256(folder/'response.txt')!=value['response_sha256']:
                raise ValueError('Text-agent cache changed')
            return (folder/'response.txt').read_text()
        if folder.exists():
            folder.rename(folder.with_name(folder.name+'-interrupted-'+uuid.uuid4().hex[:6]))
        folder.mkdir(parents=True)
        (folder/'prompt.md').write_text(prompt)
        d=Docker(folder/'audit');prefix='forge-lg-text-'+uuid.uuid4().hex[:8]
        net,proxy,driver=prefix+'-net',prefix+'-proxy',prefix+'-driver'
        try:
            d.run(['docker','network','create','--internal',net])
            d.run(hardened(proxy,net)+['-d',IMAGES['proxy']])
            d.run(['docker','network','connect','bridge',proxy])
            cmd=hardened(driver,net)+mount(self.login,'/login',volume=True)+mount(BASE,'/engine',True)
            for env in ('HTTP_PROXY','HTTPS_PROXY','ALL_PROXY','http_proxy','https_proxy'):
                cmd+=['-e',f'{env}=http://{proxy}:3128']
            cmd+=['-e','FORGE_TEXT_ONLY=1','--entrypoint','python3','-i',IMAGES['controller'],'/engine/controller.py']+([self.model] if self.model else [])
            d.run(cmd,input_text=prompt,log=folder/'transcript.jsonl',timeout=self.budgets['agent_seconds'])
            value=answer(folder/'transcript.jsonl')
            (folder/'response.txt').write_text(value)
            save(marker,{'signature':signature,'response_sha256':sha256(folder/'response.txt')})
            return value
        finally:
            invocation=folder/'invocation.json'
            if invocation.exists():
                value=read_json(invocation);value['finished']=time.time();save(invocation,value)
            d.run(['docker','logs',proxy],log=folder/'egress.log',check=False)
            for name in (driver,proxy):d.run(['docker','rm','-f',name],check=False)
            d.run(['docker','network','rm',net],check=False)
