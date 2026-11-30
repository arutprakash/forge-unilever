"""Graph B: development-only proposals, verification, paired evaluation and releases."""
from datetime import datetime,timezone
import json
from pathlib import Path
import sqlite3
import time
import uuid
from typing import TypedDict

from audit import seal_run, verify_run, sha256
from configuration import from_inputs
from pipeline import save
from .contracts import identity,read_json,release,review
from .runner import dependency_check,run,DEFAULT_BUDGETS,engine_identity
from .services import Services,BASE,inventory,snapshot
from .workflow import prompt


class ImprovementState(TypedDict,total=False):
    attempt:int
    analysis:dict
    candidate:dict
    review:dict
    feedback:dict
    evaluation:dict
    evaluation_analysis:dict
    status:str
    error:str


def improve(campaign_file, model, resume=None):
    dependency_check()
    from langgraph.graph import StateGraph,START,END
    from langgraph.checkpoint.sqlite import SqliteSaver
    campaign_file=Path(campaign_file).resolve();campaign=read_json(campaign_file)
    required={'purpose','development_runs','validation_cases','baseline_release','budgets',
              'proposal_attempts','minimum_gap_improvement','maximum_time_ratio','output_root'}
    if set(campaign)!=required or campaign['purpose']!='development':
        raise ValueError('Campaign must explicitly declare development purpose and all documented fields')
    if not model:raise ValueError('Improvement requires explicit --model')
    if type(campaign['proposal_attempts']) is not int or not 1<=campaign['proposal_attempts']<=10:
        raise ValueError('proposal_attempts must be 1..10')
    if not 0<campaign['minimum_gap_improvement']<1 or not 1<=campaign['maximum_time_ratio']<=5:
        raise ValueError('Invalid predeclared improvement thresholds')
    if not campaign['development_runs'] or not campaign['validation_cases']:
        raise ValueError('Development evidence and distinct validation cases required')
    if set(campaign['budgets'])!=set(DEFAULT_BUDGETS):raise ValueError('Freeze every budget')
    for key,value in campaign['budgets'].items():
        if type(value)is not int or value<(0 if key=='repairs' else 1):raise ValueError('Invalid campaign budget')
    def path(value):return (campaign_file.parent/Path(value)).resolve()
    baseline=release(read_json(path(campaign['baseline_release'])))
    families={r['family'] for r in campaign['development_runs']}
    if families & {r['family'] for r in campaign['validation_cases']}:
        raise ValueError('Development and transfer-validation method families must be disjoint')
    dev=[];seen=set()
    for row in campaign['development_runs']:
        source=path(row['path']);verified=verify_run(source);m=read_json(source/'manifest.json')
        if m.get('engine')!='langgraph' or m.get('phase')!='development':
            raise ValueError('Only explicitly designated LangGraph development runs may train workflow proposals')
        seen.add(m['inputs']['paper.pdf']);dev.append((source,verified,m))
    if resume:
        root=Path(resume).resolve();meta=read_json(root/'campaign.json')
        if any([meta['campaign']!=campaign,meta['model']!=model,meta['engine_sources']!=engine_identity(),
                meta['baseline']!=baseline,meta['development_seals']!=[x[1] for x in dev]]):
            raise ValueError('Resume campaign inputs changed')
        if (root/'audit-seal.json').exists():raise ValueError('Finalized campaigns cannot be resumed')
    else:
        root=path(campaign['output_root'])/('improve-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:6])
        root.mkdir(parents=True)
        save(root/'campaign.json',{'campaign':campaign,'model':model,'baseline':baseline,'engine_sources':engine_identity(),
                                   'development_seals':[x[1] for x in dev]})
        save(root/'baseline.json',baseline)
    if root.resolve().is_relative_to(BASE):raise ValueError('Campaign outputs must be outside engine sources')
    evidence=root/'development-evidence'
    if not evidence.exists():
        evidence.mkdir()
        for i,(source,verified,m) in enumerate(dev):
            dest=evidence/str(i);dest.mkdir()
            save(dest/'provenance.json',{'source':str(source),'seal':verified,'family':campaign['development_runs'][i]['family']})
            for name in ('contract.json','comparison.json','verified-records.json','graph-result.json','RESULTS.md'):
                if (source/name).is_file():
                    import shutil
                    shutil.copyfile(source/name,dest/name)
            # Explicit source snapshots permit development failure analysis, not
            # implementation context. No credentials or arbitrary transcript trees.
            result=read_json(source/'graph-result.json') if (source/'graph-result.json').exists() else {}
            for branch in ('author','generated'):
                b=result.get(branch,{})
                if b.get('locked'):
                    locked=Path(b['locked']).resolve()
                    if not locked.is_relative_to(source):raise ValueError('Source evidence escaped sealed run')
                    snapshot(locked,dest/(branch+'-source'),b['blueprint']['source_files'])
    # A generic runtime config is borrowed for Docker provisioning only. Its
    # author URL, data and PDF never enter improvement agent prompts or mounts.
    runtime_config=dev[0][2]['config']
    services=Services(root,runtime_config,model,campaign['budgets'])
    def agent(key,role,request,attachments=None,output='result.json'):
        inputs=root/'agent-inputs'/key
        if not inputs.exists():
            inputs.mkdir(parents=True);save(inputs/'request.json',request)
        elif read_json(inputs/'request.json')!=request:raise ValueError('Campaign agent input changed')
        workspace=services.agent(key,prompt('improve',{'role':role,'output_file':output,'instruction':request}),inputs,attachments)
        return read_json(workspace/output)
    def analyze(state):
        value=agent('failure-analysis','Failure Analysis Agent',{'output':'analysis.json with root_causes list, evidence list, limitations list. Classify failures; do not propose author-specific implementation hints.'}, {'/evidence':evidence},'analysis.json')
        if not isinstance(value.get('root_causes'),list) or not isinstance(value.get('evidence'),list):raise ValueError('Invalid failure analysis')
        return {'analysis':value,'attempt':0}
    def propose(state):
        attempt=state.get('attempt',0)+1
        request={'baseline':baseline,'failure_analysis':state['analysis'],'feedback':state.get('feedback'),
                 'output':'candidate.json: exactly version, planner_checks, implementation_checks, review_checks. General checks only. No permissions, evaluator, dataset-specific constants, code solutions or budget changes.'}
        candidate=release(agent(f'proposal-{attempt}','Generalization Agent',request,output='candidate.json'))
        if candidate['version']==baseline['version']:raise ValueError('Candidate requires a new version ID')
        save(root/f'candidate-{attempt}.json',candidate)
        return {'candidate':candidate,'attempt':attempt}
    def verify(state):
        value=agent(f'change-verifier-{state["attempt"]}','Change Verifier Agent',{
            'baseline':baseline,'candidate':state['candidate'],'artifact_hash':identity(state['candidate']),
            'output':'review.json: verdict pass|repairable|unsupported|inconclusive, artifact_hash, findings [{criterion,evidence,issue,requested_check}], unknowns. Detect reference leakage, paper constants, privileges or metric changes. Pass only if all checks are reusable and no unresolved issue remains.'},
            {'/evidence':evidence},'review.json')
        value=review(value,identity(state['candidate']))
        return {'review':value,'feedback':value}
    def paired_evaluation(state):
        results=[]
        for i,case in enumerate(campaign['validation_cases']):
            if sha256(path(case['paper'])) in seen:raise ValueError('Validation paper overlaps development evidence')
            cfg=from_inputs(path(case['paper']),path(case['dataset']),case['author_repo'],
                            path(case['protocol']) if case.get('protocol') else None,
                            root/'validation-runs'/str(i),'validation')
            records={}
            base_contract=None
            for label,definition in (('baseline',baseline),('candidate',state['candidate'])):
                output=root/'validation-runs'/str(i)/f'{label}-{state["attempt"]}'
                run_config=dict(cfg)
                if label=='candidate' and base_contract:
                    run_config['_frozen_contract']=base_contract
                release_path=root/f'eval-{label}-{state["attempt"]}.json';save(release_path,definition)
                if (output/'audit-seal.json').exists():
                    verify_run(output)
                else:
                    try:
                        run(run_config,model,run_id=output.name,resume=output if output.exists() else None,
                            release_file=release_path,budgets=campaign['budgets'],phase='validation',mode='controlled',suite='none',no_export=True)
                    except Exception:
                        if not (output/'audit-seal.json').exists():raise
                m=read_json(output/'manifest.json')
                if label=='baseline' and (output/'contract.json').exists():base_contract=read_json(output/'contract.json')
                if not base_contract:raise RuntimeError('Baseline has no frozen contract; paired evaluation cannot be compared')
                comparison=read_json(output/'comparison.json') if (output/'comparison.json').exists() else {}
                gaps=[v['absolute_relative_gap'] for row in comparison.get('models',[]) for v in row['metrics'].values()]
                mean=sum(gaps)/len(gaps) if gaps and all(x is not None for x in gaps) else 1.0
                records[label]={'complete':m['status']=='complete','mean_gap':mean,'elapsed_seconds':m['elapsed_seconds'],
                                'source_run':str(output),'contract_hash':identity(read_json(output/'contract.json'))}
            if records['baseline']['contract_hash']!=records['candidate']['contract_hash']:
                raise ValueError('Paired runs must share identical frozen contracts and rubrics')
            results.append(records)
        success=all(r['candidate']['complete'] and
                    r['candidate']['mean_gap']<=r['baseline']['mean_gap'] and
                    r['candidate']['elapsed_seconds']<=r['baseline']['elapsed_seconds']*campaign['maximum_time_ratio'] for r in results)
        improvement=sum(r['baseline']['mean_gap']-r['candidate']['mean_gap'] for r in results)/len(results)
        passed=success and improvement>=campaign['minimum_gap_improvement']
        evaluation={'cases':results,'accepted_by_trusted_rule':passed,'mean_absolute_gap_improvement':improvement,
                    'limits':['Transfer-validation is reused development evidence, not a final held-out test.',
                              'Numerical improvement is not proof of improved semantic fidelity.',
                              'Shared baseline contract controls this comparison; planner changes need a separate planning evaluation.']}
        save(root/f'evaluation-{state["attempt"]}.json',evaluation)
        return {'evaluation':evaluation,'feedback':{'evaluation':evaluation}}
    def evaluation_analysis(state):
        value=agent(f'evaluation-analysis-{state["attempt"]}','Evaluation Analysis Agent',{
            'trusted_results':state['evaluation'],'output':'result.json with summary, regressions and limitations. Do not alter measured outcomes or release decisions.'})
        return {'evaluation_analysis':value}
    def publish(state):
        dest=root/'release.json';save(dest,state['candidate'])
        save(root/'release-provenance.json',{'baseline':baseline['version'],'candidate':state['candidate']['version'],
             'development_seals':[x[1] for x in dev],'evaluation':state['evaluation'],'scope':'development-validated checks only; no model-weight training'})
        return {'status':'released'}
    def reject(state):return {'status':'rejected'}
    def route_review(state):
        if state['review']['verdict']=='pass':return 'evaluate'
        if state['review']['verdict']=='repairable' and state['attempt']<campaign['proposal_attempts']:return 'propose'
        return 'reject'
    def route_result(state):
        if state['evaluation']['accepted_by_trusted_rule']:return 'publish'
        return 'propose' if state['attempt']<campaign['proposal_attempts'] else 'reject'
    graph=StateGraph(ImprovementState)
    for name,fn in [('analyze',analyze),('propose',propose),('verify',verify),('evaluate',paired_evaluation),
                    ('evaluation_analysis_node',evaluation_analysis),('publish',publish),('reject',reject)]:graph.add_node(name,fn)
    graph.add_edge(START,'analyze');graph.add_edge('analyze','propose');graph.add_edge('propose','verify')
    graph.add_conditional_edges('verify',route_review,{'evaluate':'evaluate','propose':'propose','reject':'reject'})
    graph.add_edge('evaluate','evaluation_analysis_node')
    graph.add_conditional_edges('evaluation_analysis_node',route_result,{'publish':'publish','propose':'propose','reject':'reject'})
    graph.add_edge('publish',END);graph.add_edge('reject',END)
    checkpoint_root=root.parent/'graph-state';checkpoint_root.mkdir(exist_ok=True)
    finalized=False
    try:
        with sqlite3.connect(checkpoint_root/(root.name+'.sqlite'),check_same_thread=False) as connection:
            compiled=graph.compile(checkpointer=SqliteSaver(connection));cfg={'configurable':{'thread_id':root.name},'recursion_limit':100}
            existing=compiled.get_state(cfg)
            result=compiled.invoke(None if existing.values else {'status':'new'},cfg) if existing.next or not existing.values else dict(existing.values)
        save(root/'improvement-result.json',result);finalized=True
    finally:
        services.close()
        if finalized:
            seal=seal_run(root);print(f'Improvement result: {root}/improvement-result.json\nSeal: {seal}',flush=True)
    return root
