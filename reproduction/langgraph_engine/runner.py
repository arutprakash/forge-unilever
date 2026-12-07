"""Persistent runner and curated exports, with no execution at import time."""
from datetime import datetime,timezone
import csv
import importlib.metadata
import fcntl
import json
from pathlib import Path
import re
import shutil
import sqlite3
import time
import uuid

from audit import sha256, seal_run, verify_run
from pipeline import save, file_inventory
from .contracts import identity, read_json, release, safe_file
from .methodology import describe_reference, paper_discrepancies
from .services import Services, BASE, profile_csv, inventory

DEFAULT_BUDGETS={'repairs':2,'tool_calls':40,'agent_seconds':900,
                 'training_seconds':7200,'inference_seconds':7200,'window_seconds':60}


def dependency_check():
    try:
        from langgraph.graph import StateGraph
        from langgraph.checkpoint.sqlite import SqliteSaver
        import numpy
    except ImportError as exc:
        raise RuntimeError('Install optional host dependencies from reproduction/langgraph_engine/requirements.txt in a separate virtual environment. No installation or training is automatic.') from exc


def engine_identity():
    shared={name:sha256(BASE.parent/name) for name in
            ('pipeline.py','configuration.py','audit.py','benchmark.py','suites.py')}
    return {'langgraph':file_inventory(BASE),'shared_helpers':shared,
            'docker_runtime_sources':file_inventory(BASE.parent/'docker')}


def source_identity(config):
    return {'paper.pdf':sha256(config['paper']),'dataset.csv':sha256(config['dataset'])}


def export(root):
    root=Path(root).resolve();verified=verify_run(root)
    manifest=read_json(root/'manifest.json');state=read_json(root/'graph-result.json')
    if manifest['status']!='complete':raise ValueError('Only complete LangGraph runs can be exported')
    dest=root.parent.parent/'committed'/root.name
    if dest.exists():
        verify_run(dest)
        if read_json(dest/'provenance.json')['source_seal']!=verified:raise ValueError('Export provenance changed')
        return dest
    dest.parent.mkdir(parents=True,exist_ok=True)
    import tempfile
    with tempfile.TemporaryDirectory(prefix='.lg-export-',dir=dest.parent) as tmp:
        folder=Path(tmp)
        for name in ('contract.json','contract-lock.json','comparison.json','verified-records.json','narrative.json','RESULTS.md'):
            shutil.copyfile(safe_file(root,name),folder/name)
        b=state['generated']
        for name in b['blueprint']['source_files']:
            source=safe_file(b['locked'],name)
            target=folder/'generated-code'/name;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source,target)
        save(folder/'provenance.json',{'engine':'langgraph','source_run':str(root),'source_seal':verified,
             'inputs':manifest['inputs'],'images':read_json(root/'images.json'),
             'release':manifest['release'],'engine_sources':manifest['engine_sources'],
             'recheck_origin':manifest.get('recheck'),
             'author_commit':state['author'].get('author_commit'),
             'excludes':['checkpoints','predictions','author checkout','input PDF/CSV','raw transcripts']})
        for branch in ('author','generated'):
            destination=folder/'results'/branch;destination.mkdir(parents=True)
            shutil.copyfile(safe_file(root,f'results/{branch}/metrics.json'),destination/'metrics.json')
        if (root/'alignment/suite-results.json').exists():
            (folder/'benchmark').mkdir()
            for name in ('RESULTS.md','suite-results.json','high.txt','low.txt','mixed.txt'):
                if (root/'alignment'/name).is_file():shutil.copyfile(root/'alignment'/name,folder/'benchmark'/name)
        (folder/'README.md').write_text('# LangGraph reproduction export\n\nSee RESULTS.md, contract.json and provenance.json. Generated code uses the streaming inference contract described in reproduction/langgraph_engine/README.md. Original archives retain model checkpoints.\n')
        seal_run(folder);folder.rename(dest)
    return dest


def run(config, model, run_id=None, resume=None, release_file=None, budgets=None,
        mode='controlled', phase='development', suite='none', no_export=False):
    dependency_check()
    from langgraph.checkpoint.sqlite import SqliteSaver
    from .workflow import Workflow
    budgets=dict(budgets or DEFAULT_BUDGETS)
    for key,value in budgets.items():
        if key not in DEFAULT_BUDGETS or type(value)is not int or value < (0 if key=='repairs' else 1):
            raise ValueError('Invalid frozen budget')
    if set(budgets)!=set(DEFAULT_BUDGETS):raise ValueError('Incomplete frozen budgets')
    rel=release(read_json(release_file or BASE/'releases/base.json'))
    started=time.monotonic()
    if resume:
        root=Path(resume).resolve();manifest=read_json(root/'manifest.json')
        if manifest.get('engine')!='langgraph':raise ValueError('Cannot resume a legacy run with LangGraph')
        if manifest['status'] in ('complete','failed','unsupported','inconclusive'):
            raise ValueError('Finalized attempts are immutable; create a new attempt instead')
        if any([manifest['config']!=config,manifest['release']!=rel,manifest['budgets']!=budgets,
                manifest['model']!=model,manifest['engine_sources']!=engine_identity(),
                manifest['inputs']!=source_identity(config),manifest['mode']!=mode,
                manifest['phase']!=phase,manifest['suite']!=suite]):
            raise ValueError('Resume requires identical inputs, engine, configuration, model, release and budgets')
    else:
        run_id=run_id or 'lg-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,90}',run_id):raise ValueError('Unsafe run ID')
        root=Path(config['output_root'])/run_id;root.mkdir(parents=True,exist_ok=False)
        manifest={'engine':'langgraph','status':'running','config':config,'model':model,'release':rel,
                  'budgets':budgets,'inputs':source_identity(config),'engine_sources':engine_identity(),
                  'model_identity_status':'explicit request' if model else 'Codex default; actual identity not independently resolved',
                  'mode':mode,'phase':phase,'suite':suite,'started_utc':datetime.now(timezone.utc).isoformat()}
        (root/'inputs').mkdir()
        shutil.copyfile(config['paper'],root/'inputs/paper.pdf')
        save(root/'inputs/dataset_profile.json',profile_csv(config['dataset']))
        save(root/'manifest.json',manifest)
    if root.resolve().is_relative_to(BASE):
        raise ValueError('Run outputs must live outside the engine source directory')
    # Checkpoint DB lives outside the artifact seal; final checkpoint writes cannot
    # invalidate the immutable run inventory. Never mount it into an agent.
    checkpoints=root.parent.parent/'graph-state';checkpoints.mkdir(exist_ok=True)
    db=checkpoints/(root.name+'.sqlite')
    lock_file=(checkpoints/(root.name+'.lock')).open('a+')
    try:fcntl.flock(lock_file,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        lock_file.close();raise RuntimeError('Another process owns this run checkpoint')
    environment={name:importlib.metadata.version(name) for name in
                 ('langgraph','langgraph-checkpoint-sqlite','numpy')}
    environment_file=root/'host-environment.json'
    if environment_file.exists() and read_json(environment_file)!=environment:
        lock_file.close();raise ValueError('Host dependency versions changed; resume refused')
    save(environment_file,environment)
    services=Services(root,config,model,budgets)
    workflow=Workflow(services,config,rel,budgets,mode,phase,suite)
    state={}
    interrupted=False
    try:
        with sqlite3.connect(db,check_same_thread=False) as connection:
            saver=SqliteSaver(connection)
            graph=workflow.graph(saver)
            cfg={'configurable':{'thread_id':root.name},'recursion_limit':200}
            checkpoint=graph.get_state(cfg)
            if checkpoint.values and not checkpoint.next:
                state=dict(checkpoint.values)
            else:
                state=graph.invoke(None if checkpoint.values else {'status':'new'},cfg)
        save(root/'graph-result.json',dict(state))
        manifest['status']='complete' if state.get('status')=='verified' else state.get('status','failed')
        if manifest['status'] not in ('complete','unsupported','inconclusive'):manifest['status']='failed'
        manifest['alignment_status']=state.get('alignment',{}).get('status','not_run')
    except KeyboardInterrupt:
        interrupted=True;manifest['status']='interrupted'
        raise
    except BaseException as exc:
        # Incomplete nodes can be resumed with unchanged inputs. Any final-test
        # exposure remains recorded and can never route back into development.
        manifest['status']='interrupted';manifest['error']=str(exc)
        interrupted=True
        raise
    finally:
        services.close()
        manifest['elapsed_seconds']=manifest.get('elapsed_seconds',0)+time.monotonic()-started
        manifest['finished_utc']=datetime.now(timezone.utc).isoformat()
        save(root/'manifest.json',manifest)
        lines=['# LangGraph reproduction', '',f'Status: {manifest["status"]}',f'Mode: {mode}; phase: {phase}',
               f'Model: {model}; release: {rel["version"]}', '',
               '## Independent outcomes', '',
               f'- Execution / protocol verification: {state.get("status","interrupted")}',
               f'- Numerical comparison: {state.get("comparison",{}).get("outcome","unavailable")}',
               f'- Alignment stage: {state.get("alignment",{}).get("status","not_run")}',
               '- Reference acceptance means author-code fidelity; paper-only fidelity is assessed separately.',
               '- Method and training verifiers supply evidence, not correctness proofs.',
               '- Epoch records are declarations checked against logs, not trusted optimizer instrumentation.',
               '- Post-test feedback is never routed to implementation agents.', '']
        differences=paper_discrepancies(state.get('author',{}))
        if differences:
            lines+=['## Author reference versus paper', '',
                    'The reference preserves author code; these differences do not assert paper fidelity.', '']
            lines+=['- '+row['choice']+': '+row['description'].replace('\n',' ') for row in differences]
            lines+=['']
        if state.get('error') or manifest.get('error'):lines+=['Error: '+str(state.get('error') or manifest.get('error')),'']
        if state.get('comparison',{}).get('seeds'):
            lines += ['Metrics are arithmetic means over shared seeds: '+
                      ', '.join(map(str,state['comparison']['seeds']))+'.', '']
        if state.get('comparison',{}).get('models'):
            lines+=['| Model | Metric | Author | Generated | Relative gap |','|---|---|---:|---:|---:|']
            for row in state['comparison']['models']:
                for metric,v in row['metrics'].items():
                    gap=f'{v["relative_gap"]:.2%}' if v['relative_gap'] is not None else 'undefined'
                    lines.append(f'| {row["model"]} | {metric} | {v["author"]:.6f} | {v["generated"]:.6f} | {gap} |')
        (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
        services.docker.journal.emit('run_finished',status=manifest['status'],elapsed_seconds=manifest['elapsed_seconds'])
        if not interrupted:
            seal=seal_run(root);print(f'LangGraph report: {root/"RESULTS.md"}\nSeal: {seal}',flush=True)
        else:
            # Working evidence remains open for a node to resume. Do not
            # advertise a final run seal for an interrupted attempt.
            print(f'Interrupted LangGraph run: {root}; resume with identical flags plus --resume {root}',flush=True)
        lock_file.close()
    lock_file.close()
    if manifest['status']=='complete' and not no_export:
        print(f'Curated export: {export(root)}',flush=True)
    if manifest['status']!='complete':raise RuntimeError(f'LangGraph attempt {manifest["status"]}; inspect {root/"RESULTS.md"}')
    return root


def benchmark(run_dir,model):
    """Post-run evaluation of frozen criteria without changing the source seal."""
    dependency_check()
    from .workflow import Workflow
    from .alignment import evaluate_alignment
    source=Path(run_dir).resolve();verified=verify_run(source)
    manifest=read_json(source/'manifest.json')
    if manifest.get('engine')!='langgraph' or manifest['status']!='complete':
        raise ValueError('Requires a completed sealed LangGraph run')
    state=read_json(source/'graph-result.json')
    root=source.parent.parent/'evaluations'/source.name/('lg-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6])
    root.mkdir(parents=True);(root/'inputs').mkdir()
    for name in ('paper.pdf','dataset_profile.json'):
        shutil.copyfile(source/'inputs'/name,root/'inputs'/name)
    service=Services(root,manifest['config'],model,manifest['budgets'])
    workflow=Workflow(service,manifest['config'],manifest['release'],manifest['budgets'],manifest['mode'],manifest['phase'],'autoreproduce')
    result={'source_run':str(source),'source_seal':verified,'engine':'langgraph','status':'running'}
    try:
        result['evaluation']=evaluate_alignment(workflow,state)
        if verify_run(source)!=verified:raise ValueError('Source run changed during evaluation')
        result['status']='complete'
    except BaseException as exc:
        result.update(status='failed',error=str(exc));raise
    finally:
        service.close();save(root/'evaluation.json',result)
        seal=seal_run(root);print(f'LangGraph evaluation: {root}\nSeal: {seal}',flush=True)
    return root


def recheck(run_dir, model=None, no_export=False):
    """Re-review complete numerical evidence after a result-review-only stop.

    No training, inference, protected data reads or feedback to implementations.
    The original sealed archive is verified before and after a separate review.
    """
    dependency_check()
    from .workflow import Workflow
    from benchmark import score
    source=Path(run_dir).resolve();original=verify_run(source)
    old=read_json(source/'manifest.json');state=read_json(source/'graph-result.json')
    if (old.get('engine')!='langgraph' or old['status']!='inconclusive' or
            state.get('status')!='inconclusive' or not (source/'test-exposure.json').exists() or
            not all(state.get(branch,{}).get('status')=='accepted' for branch in ('author','generated')) or
            not all(branch in state.get('metrics',{}) for branch in ('author','generated'))):
        raise ValueError('Recheck requires a sealed result-review-only inconclusive run with both branches accepted')
    for branch in ('author','generated'):
        record=state[branch]
        for value in [record['locked'],*record['trained_seeds'].values()]:
            if not Path(value).resolve().is_relative_to(source):
                raise ValueError('Recheck branch artifact is outside its sealed source archive')
    stages={branch:{'status':'evaluated','training_review':state[branch]['training_review']['verdict']}
            for branch in ('author','generated')}
    comparison=score(state['metrics']['author'],state['metrics']['generated'],
                     old['config']['benchmark_policy'],stages)
    if 'reference_scope' in state['comparison']:
        comparison=describe_reference(comparison,state['author'])
    if comparison!=state['comparison']:
        raise ValueError('Original comparison differs from recomputed trusted records')
    name='lg-recheck-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6]
    root=source.parent/name;root.mkdir()
    origin={'source_run':str(source),'source_seal':original,
            'original_images':read_json(source/'images.json'),
            'original_input_hashes':old.get('inputs',{}),'scope':'Post-test result review only; no training, inference, data or model changes.'}
    save(root/'recheck-origin.json',origin)
    events=[json.loads(line) for line in (source/'audit/events.jsonl').read_text().splitlines()]
    save(root/'original-stream-events.json',[event for event in events if event['event'] in ('stream_started','stream_complete')])
    shutil.copytree(source/'inputs',root/'inputs')
    for filename in ('contract.json','contract-lock.json','comparison.json','test-exposure.json'):
        shutil.copyfile(source/filename,root/filename)
    for branch in ('author','generated'):
        path=root/'results'/branch;path.mkdir(parents=True)
        save(path/'metrics.json',state['metrics'][branch])
    manifest={**old,'status':'running','model':model if model is not None else old['model'],
              'engine_sources':engine_identity(),'recheck':origin,
              'started_utc':datetime.now(timezone.utc).isoformat()}
    save(root/'manifest.json',manifest)
    service=Services(root,old['config'],manifest['model'],old['budgets'])
    workflow=Workflow(service,old['config'],old['release'],old['budgets'],old['mode'],old['phase'],old['suite'])
    started=time.monotonic()
    state={**state,'status':'evaluated'}
    try:
        state.update(workflow.result_verify(state))
        if state['status']=='verified':state.update(workflow.alignment(state))
        state.update(workflow.report(state))
        if verify_run(source)!=original:raise ValueError('Original archive changed during recheck')
        manifest['status']='complete' if state['status']=='verified' else 'inconclusive'
        manifest['alignment_status']=state.get('alignment',{}).get('status','not_run')
    except BaseException as exc:
        manifest.update(status='failed',error=str(exc));raise
    finally:
        service.close()
        manifest['elapsed_seconds']=time.monotonic()-started
        manifest['finished_utc']=datetime.now(timezone.utc).isoformat()
        save(root/'graph-result.json',state);save(root/'manifest.json',manifest)
        lines=['# LangGraph result recheck','',f'Status: {manifest["status"]}',
               'Numerical comparison: '+state['comparison']['outcome'],
               'Shared seeds: '+', '.join(map(str,state['comparison']['seeds'])),
               'Original sealed run: '+str(source),'',origin['scope'],'',
               'See comparison.json, results/, agents/result-verifier/, and alignment/ for evidence.']
        lines += ['', '| Model | Metric | Author mean | Generated mean | Relative gap |',
                  '|---|---|---:|---:|---:|']
        for row in state['comparison']['models']:
            for metric,value in row['metrics'].items():
                gap=f'{value["relative_gap"]:+.2%}' if value['relative_gap'] is not None else 'undefined'
                lines.append(f'| {row["model"]} | {metric} | {value["author"]:.6f} | {value["generated"]:.6f} | {gap} |')
        if (root/'alignment/RESULTS.md').exists():
            lines += ['', '[Alignment scores and comments](alignment/RESULTS.md)']
        if manifest.get('error'):lines+=['',manifest['error']]
        (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
        seal=seal_run(root);print(f'Rechecked report: {root/"RESULTS.md"}\nSeal: {seal}',flush=True)
    if manifest['status']=='complete' and not no_export:print(f'Curated export: {export(root)}',flush=True)
    if manifest['status']!='complete':raise RuntimeError('Result recheck did not pass; inspect '+str(root/'RESULTS.md'))
    return root
