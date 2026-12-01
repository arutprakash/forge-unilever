"""Regression coverage for the new engine's stage, seed and evaluator boundaries."""
import copy
from datetime import datetime, timedelta
import json
import io
from pathlib import Path
import sys
import shutil
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
try:
    import numpy as np
    import langgraph
except ImportError:
    np=None

if np is not None:
    import pipeline
    from langgraph_engine.contracts import contract, identity, review
    from langgraph_engine.methodology import validate_paper_support, review_requirements, quote_matches
    from langgraph_engine.planning import target_catalog, validate_targets
    from langgraph_engine.execution import validate_training, can_repair_review
    from langgraph_engine.services import Services
    from langgraph_engine.workflow import Workflow


@unittest.skipIf(np is None,'NumPy and LangGraph required')
class NewEngineTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        (self.root/'inputs').mkdir()
        (self.root/'inputs/paper.pdf').write_bytes(b'paper fixture')
        pipeline.save(self.root/'inputs/dataset_profile.json',{'rows':21})
        self.dataset=self.root/'data.csv'
        start=datetime(2020,1,1)
        self.dataset.write_text('date,x\n'+''.join(f'{start+timedelta(hours=i)},{i}\n' for i in range(21)))
        protocol=pipeline.validate_protocol(json.loads((BASE/'presets/dlinear-etth1.json').read_text())['protocol'])
        protocol.update(models=['M'],features=['x'],lookback=3,horizon=2,
                        split={'train_end':10,'validation_end':15,'test_end':21})
        self.protocol=protocol
        self.specification={'method':'Fixture method','task':'forecasting','evidence':['paper p. 1'],
                            'assets':[],'uncertainties':[], 'targets':[{
            'id':'Main','role':'primary','estimator':{'kind':'iterative','optimizer':'Adam'},
            'support':{'page':1,'quote':'We introduce the fixture method.'}}]}
        self.value={'mode':'controlled','adapter':'point_forecasting','protocol':protocol,
                    'method_settings':{'paper_choices':{'bias':{'status':'unspecified','value':None,'evidence':[]}},
                                       'target_models':[{'model':'M','target_id':'Main','selection_reason':'Primary method'}]},
                    'rubric':[{'id':i,'criterion':'Criterion '+str(i),'evidence':['paper p. 1'],'max_score':20} for i in range(1,6)],
                    'assumptions':[],'unresolved':[],'target_claim':'Controlled fixture'}
        self.config={'protocol':protocol,'dataset':str(self.dataset),
                     'benchmark_policy':json.loads((BASE/'benchmark-policy.json').read_text())}
        self.budgets={'repairs':1,'training_seconds':60}
        self.release={'version':'test','review_checks':['Require executable source evidence.'],
                      'implementation_checks':[],'planner_checks':[]}
        self.real=Services(self.root,self.config,None,self.budgets)
        self.real.ensure=lambda:None
        self.services=SimpleNamespace(root=self.root,docker=self.real.docker)
        self.services.paper_pages=lambda:['We introduce the fixture method.']
        self.prompts=[];self.trained=[];self.streams=[]
        self.services.agent=self.agent
        self.services.fetch=self.fetch
        self.services.train=self.train
        self.services.stream_inference=self.stream
        self.workflow=Workflow(self.services,self.config,self.release,self.budgets,'controlled','development','none')

    def agent(self,key,text,inputs,attachments=None,previous=None):
        self.prompts.append((key,text,attachments))
        folder=self.root/'fake-agents'/key;folder.mkdir(parents=True)
        if '-implement-' in key:
            (folder/'train.py').write_text('# fixture training entrypoint\n')
            (folder/'predict.py').write_text('# fixture streaming entrypoint\n')
            (folder/'implementation.md').write_text('Fixture implementation')
            (folder/'adaptation.patch').write_text('No architecture changes')
            pipeline.save(folder/'blueprint.json',{
                'source_files':['train.py','predict.py'],
                'train_commands':[{'model':'M','argv':['python','train.py']}],
                'inference_commands':[{'model':'M','argv':['python','predict.py']}],
                'inference_files':['predict.py','checkpoints/M.pt']})
        else:
            detail=json.loads(text.split('HOST REQUEST:\n')[1])
            value={'verdict':'pass','artifact_hash':detail['artifact_hash'],'findings':[],'unknowns':[]}
            if key.startswith('author-verify-') and getattr(self,'reference_discrepancy',None):
                value['paper_discrepancies']=[self.reference_discrepancy]
            pipeline.save(folder/'review.json',value)
        return folder

    def fetch(self):
        path=self.root/'reference';path.mkdir(exist_ok=True)
        return path,'a'*40

    def train(self,branch,locked,blueprint,inputs,attempt,seed):
        active=json.loads((inputs/'protocol.json').read_text())
        self.assertEqual(active['seed'],seed)
        self.assertEqual(active['seeds'],[42,43,44])
        self.assertEqual(len((inputs/'dataset.csv').read_text().splitlines()),16) # no test rows
        self.trained.append((branch,seed))
        def transport(docker,command,**kwargs):
            if command[:2]!=['docker','run']:return SimpleNamespace(returncode=0)
            self.assertIn(f'PYTHONHASHSEED={seed}',command)
            mounts=[command[i+1] for i,x in enumerate(command) if x=='--mount']
            workspace=Path(next(x.split('source=')[1].split(',')[0] for x in mounts if 'target=/workspace' in x))
            self.assertFalse((workspace/'checkpoints/M.pt').exists())
            (workspace/'checkpoints').mkdir()
            (workspace/'checkpoints/M.pt').write_text(str(seed))
            pipeline.save(workspace/'training-evidence.json',{'models':[{
                'model':'M','seed':seed,'epochs':[{'epoch':1,'learning_rate':.001,'validation_mse':.5}],
                'selected_epoch':1,'checkpoint':'checkpoints/M.pt'}]})
            if kwargs.get('log'):Path(kwargs['log']).write_text(json.dumps({
                'event':'epoch','model':'M','seed':seed,'epoch':1,'learning_rate':.001,
                'validation_mse':.5,'train_windows':6,'validation_windows':4})+'\n')
            return SimpleNamespace(returncode=0)
        with patch.object(pipeline.Docker,'run',transport):
            return self.real.train(branch,locked,blueprint,inputs,attempt,seed)

    def stream(self,source,entry,windows,destination):
        seed=int((source/'checkpoints/M.pt').read_text())
        self.streams.append((seed,str(destination)))
        arrays=[]
        for window,shape in windows:
            # Linear fixture data: extrapolate using only the provided window.
            truth=window[-1]+np.arange(1,shape[0]+1)[:,None]/np.std(np.arange(10))
            offset=getattr(self,'generated_offset',0) if 'generated' in source.parts else 0
            arrays.append(truth+(seed-41)+offset)
        np.save(destination,np.stack(arrays))
        self.real.docker.journal.emit('stream_complete',model=entry['model'],windows=len(arrays),
                                      predictions_sha256=pipeline.digest(destination))

    def test_both_branches_train_every_seed_and_average_real_replay_metrics(self):
        state={'contract':self.value}
        for branch in ('author','generated'):
            state.update(self.workflow.branch(branch,state))
            self.assertEqual(state[branch]['status'],'accepted')
        self.assertEqual(self.trained,[(b,s) for b in ('author','generated') for s in (42,43,44)])
        result=self.workflow.evaluate(state)
        self.assertEqual(result['status'],'evaluated')
        for branch in ('author','generated'):
            metrics=result['metrics'][branch]
            self.assertEqual(metrics['seeds'],[42,43,44])
            self.assertAlmostEqual(metrics['results'][0]['mse'],14/3)
            self.assertAlmostEqual(metrics['results'][0]['mae'],2)
            self.assertEqual([round(x['metrics']['results'][0]['mse']) for x in metrics['per_seed']],[1,4,9])
        self.assertEqual(len(self.streams),12) # 2 branches x 3 seeds x 2 fresh passes
        self.assertEqual(result['comparison']['outcome'],'numerical_match')
        self.assertTrue((self.root/'test-exposure.json').exists())
        state.update(result)
        reviewed=self.workflow.result_verify(state)
        self.assertEqual(reviewed['status'],'verified')
        detail=json.loads(self.prompts[-1][1].split('HOST REQUEST:\n')[1])
        self.assertEqual(detail['stage'],'results')
        self.assertIn('NUMERICAL RECORD REVIEW ONLY',detail['scope'])
        provenance=json.loads((self.root/'result-evidence/provenance.json').read_text())
        self.assertEqual(set(provenance['branches']),{'author','generated'})
        self.assertEqual(len(provenance['stream_events']),12)
        for receipt in provenance['branches'].values():
            self.assertEqual(identity(receipt['reviewed_source_inventory']),
                             receipt['implementation_review']['artifact_hash'])
            self.assertEqual(identity(receipt['training_inventory']),
                             receipt['training_review']['artifact_hash'])
        state['generated']['trained_seeds'].pop('43')
        with self.assertRaisesRegex(ValueError,'all three'):
            self.workflow.evaluate(state)

    def test_post_test_recheck_reuses_sealed_results_without_training_or_inference(self):
        from langgraph_engine.runner import recheck
        state={'contract':self.value}
        for branch in ('author','generated'):state.update(self.workflow.branch(branch,state))
        state.update(self.workflow.evaluate(state))
        state['status']='inconclusive'
        state['result_review']={'verdict':'inconclusive','findings':[], 'unknowns':['Review context gap']}
        for name,value in {'contract.json':self.value,'contract-lock.json':{},'images.json':{},
                           'graph-result.json':state}.items():pipeline.save(self.root/name,value)
        pipeline.save(self.root/'manifest.json',{'engine':'langgraph','status':'inconclusive',
            'model':None,'config':self.config,'release':self.release,'budgets':self.budgets,
            'mode':'controlled','phase':'development','suite':'none'})
        pipeline.seal_run(self.root)
        original=pipeline.verify_run(self.root)
        trained=list(self.trained);streams=list(self.streams)
        def service(root,*args):
            self.addCleanup(shutil.rmtree,root,True)
            def agent(key,text,inputs,attachments=None):
                output=root/'agents'/key/'workspace';output.mkdir(parents=True)
                detail=json.loads(text.split('HOST REQUEST:\n')[1])
                pipeline.save(output/'review.json',{'verdict':'pass','artifact_hash':detail['artifact_hash'],
                                                    'findings':[],'unknowns':[]})
                return output
            return SimpleNamespace(root=root,docker=pipeline.Docker(root/'audit'),agent=agent,
                close=lambda:None,text_agent=lambda *args:json.dumps({'summary':'Numerical records verified','claims':[]}))
        with patch('langgraph_engine.runner.Services',side_effect=service):
            target=recheck(self.root,no_export=True)
        self.assertEqual(json.loads((target/'manifest.json').read_text())['status'],'complete')
        self.assertEqual(pipeline.verify_run(self.root),original)
        self.assertEqual(self.trained,trained)
        self.assertEqual(self.streams,streams)
        pipeline.verify_run(target)

    def test_reference_discrepancy_is_reported_without_leaking_or_forcing_a_match(self):
        self.reference_discrepancy={
            'choice':'indexing','description':'REFERENCE-SPECIFIC index-zero convention differs from paper indexing',
            'paper_evidence':['paper p. 2: inserts zero component'],
            'author_evidence':['original/model.py:10']}
        self.generated_offset=1
        state={'contract':self.value}
        for branch in ('author','generated'):
            state.update(self.workflow.branch(branch,state))
            self.assertEqual(state[branch]['status'],'accepted')
        self.assertEqual(state['author']['review']['paper_discrepancies'],[self.reference_discrepancy])
        inputs=self.root/'agent-inputs/generated-development-1'
        self.assertNotIn('REFERENCE-SPECIFIC',''.join(path.read_text() for path in inputs.glob('*.json')))
        for key,text,attachments in self.prompts:
            if key.startswith('generated-'):
                self.assertNotIn('REFERENCE-SPECIFIC',text)
                self.assertNotIn('/author-repo',attachments or {})
        result=self.workflow.evaluate(state)
        self.assertEqual(result['status'],'evaluated')
        self.assertEqual(result['comparison']['outcome'],'metric_mismatch')
        self.assertEqual(result['comparison']['reference_paper_discrepancies'],[self.reference_discrepancy])
        self.assertIn('paper fidelity is assessed separately',result['comparison']['reference_scope'])

    def test_paper_discrepancy_does_not_excuse_modified_reference_code(self):
        discrepancy={'choice':'layout','description':'Paper and repository differ',
                     'paper_evidence':['paper p. 2'],'author_evidence':['model.py:1']}
        passed={'verdict':'pass','artifact_hash':'sig','findings':[],'unknowns':[],
                'paper_discrepancies':[discrepancy]}
        self.assertEqual(review(copy.deepcopy(passed),'sig')['verdict'],'pass')
        self.assertEqual(review(copy.deepcopy(passed),'sig',branch_role='author_reference')['verdict'],'pass')
        self.assertEqual(review(copy.deepcopy(passed),'sig',branch_role='result_review')['verdict'],'pass')
        for role in ('paper_only','host_review'):
            with self.subTest(role=role),self.assertRaisesRegex(ValueError,'reserved for author-reference'):
                review(copy.deepcopy(passed),'sig',branch_role=role)
        blocked={**passed,'findings':[{'criterion':'reference integrity','evidence':['adaptation.patch:1'],
                 'issue':'The adaptation changes original model computations',
                 'requested_check':'Restore original operations'}]}
        with self.assertRaises(ValueError):review(blocked,'sig')
        blocked['verdict']='repairable'
        self.assertEqual(review(blocked,'sig')['verdict'],'repairable')
        invalid=copy.deepcopy(passed);invalid['paper_discrepancies'][0]['author_evidence']=[]
        with self.assertRaisesRegex(ValueError,'author evidence'):review(invalid,'sig')

    def test_explicit_paper_requirements_need_a_matching_literal_quote(self):
        value=copy.deepcopy(self.value)
        value['method_settings']['paper_choices']['dc']={
            'status':'explicit','value':'Insert zero-frequency zero',
            'evidence':['paper p. 2'],'support':{
                'page':2,'quote':'An additional zero is introduced as the zero-frequency component.'}}
        contract(value)
        pages=['Introduction','An additional zero is introduced as the zero-frequency\ncomponent.']
        self.assertEqual(validate_paper_support(value,pages),value)
        value['method_settings']['paper_choices']['dc']['support']['page']=1
        with self.assertRaisesRegex(ValueError,'no matching quote'):validate_paper_support(value,pages)
        value['method_settings']['paper_choices']['dc']['support']['page']=3
        with self.assertRaises(ValueError):validate_paper_support(value,pages)
        value['method_settings']['paper_choices']['dc'].pop('support')
        with self.assertRaisesRegex(ValueError,'literal quote'):contract(value)

    def test_pdf_line_end_hyphenation_preserves_literal_evidence(self):
        self.assertTrue(quote_matches('superior to existing models','superior to exist-\ning models'))
        self.assertTrue(quote_matches('closed-form solver','a closed-form solver'))
        self.assertFalse(quote_matches('closedform solver','a closed-form solver'))
        self.assertFalse(quote_matches('superior to all models','superior to exist-\ning models'))

    def test_planner_rejects_fabricated_support_before_semantic_review(self):
        value=copy.deepcopy(self.value)
        value['method_settings']['paper_choices']['axis']={
            'status':'explicit','value':'Use an exact tensor axis',
            'evidence':['paper p. 1'],'support':{'page':1,'quote':'The paper specifies an exact tensor axis.'}}
        self.services.paper_pages=lambda:['The paper only describes the concept.']
        def planner(*args):
            output=self.root/'planner';output.mkdir()
            pipeline.save(output/'contract.json',value)
            return output
        self.services.agent=planner
        result=self.workflow.plan({'specification':{},'plan_attempt':0})
        self.assertEqual(result['proposal'],{})
        self.assertIn('no matching quote',result['protocol_review']['validation_error'])

    def test_trusted_paper_extract_is_cached_and_bound_to_original_pdf(self):
        calls=[]
        def docker(d,command,**kwargs):
            calls.append(command)
            return SimpleNamespace(returncode=0,stdout=json.dumps(['Actual page one','Actual page two']))
        with patch.object(pipeline.Docker,'run',docker):
            self.assertEqual(self.real.paper_pages(),['Actual page one','Actual page two'])
            self.assertEqual(self.real.paper_pages(),['Actual page one','Actual page two'])
        self.assertEqual(sum(command[:2]==['docker','run'] for command in calls),1)
        (self.root/'inputs/paper.pdf').write_bytes(b'changed paper')
        with self.assertRaisesRegex(ValueError,'input changed'):self.real.paper_pages()

    def test_malformed_discrepancy_record_retries_without_dropping_findings(self):
        count=[]
        def verifier(key,text,inputs,attachments):
            count.append((key,text))
            output=self.root/key;output.mkdir()
            row={'verdict':'repairable','artifact_hash':'sig','unknowns':[],
                 'findings':[{'criterion':'reference integrity','evidence':['adaptation.patch:1'],
                              'issue':'Changed original operations','requested_check':'Restore original'}]}
            if len(count)==1:row['paper_discrepancies']=[{'choice':'incomplete'}]
            pipeline.save(output/'review.json',row)
            return output
        self.services.agent=verifier
        inputs=self.workflow.inputs('review-format',{'protocol.json':self.protocol})
        result=self.workflow.verifier('author-verify-1','Verify reference',inputs,{},'sig')
        self.assertEqual(result['verdict'],'repairable')
        self.assertEqual(len(result['findings']),1)
        self.assertEqual([key for key,_ in count],['author-verify-1','author-verify-1-format-1'])
        self.assertIn('never erase problems',count[1][1])

    def test_training_review_receives_prior_approval_and_author_only_provenance(self):
        state={'contract':self.value}
        for branch in ('author','generated'):state.update(self.workflow.branch(branch,state))
        for branch in ('author','generated'):
            inputs=self.root/'agent-inputs'/f'{branch}-training-review-inputs-1'
            receipt=json.loads((inputs/'source-approval.json').read_text())
            self.assertEqual(receipt['implementation_review']['verdict'],'pass')
            self.assertEqual(identity(receipt['reviewed_source_inventory']),
                             receipt['implementation_review']['artifact_hash'])
            self.assertEqual(receipt['locked_source_inventory'],receipt['lock_record']['source'])
            self.assertEqual((inputs/'adaptation-record.json').exists(),branch=='author')
            key,text,mounts=next(row for row in self.prompts if row[0]==f'{branch}-training-verify-1')
            self.assertEqual('/author-repo' in mounts,branch=='author')
            detail=json.loads(text.split('HOST REQUEST:\n')[1])
            self.assertEqual(detail['stage'],'training')
            self.assertIn('already approved',detail['scope'])
            self.assertIn('do not require that review to be repeated',detail['scope'])
        self.assertIn('Preserve the actual author model',review_requirements('author','implementation'))
        self.assertIn('TRAINING EXECUTION REVIEW',review_requirements('author','training'))

    def test_frozen_design_is_revalidated_against_actual_dataset(self):
        self.config['_frozen_contract']=copy.deepcopy(self.value)
        state={'specification':self.specification}
        self.assertEqual(self.workflow.plan(state)['proposal']['protocol'],self.protocol)
        self.dataset.write_text(self.dataset.read_text().replace('date,x','date,other',1))
        with self.assertRaisesRegex(ValueError,'CSV'):
            self.workflow.plan(state)

    def test_stage_review_has_trusted_evaluator_and_no_test_data(self):
        inputs=self.workflow.inputs('protocol-test',{'protocol.json':self.protocol})
        self.workflow.verifier('protocol-review-1','Check design',inputs,{},'sig')
        _,text,attachments=self.prompts[-1]
        detail=json.loads(text.split('HOST REQUEST:\n')[1])
        self.assertEqual(detail['stage'],'protocol')
        self.assertIn('PRE-IMPLEMENTATION PROTOCOL REVIEW ONLY',detail['scope'])
        self.assertIn('/evidence',attachments)
        self.assertTrue((attachments['/evidence']/'evaluate.py').exists())
        self.assertFalse(list(attachments['/evidence'].glob('*.csv')))
        execution=json.loads((inputs/'execution-contract.json').read_text())
        self.assertEqual(execution['seeds'],[42,43,44])

    def test_unspecified_architecture_cannot_freeze_a_prohibition(self):
        self.assertEqual(contract(copy.deepcopy(self.value))['method_settings']['paper_choices']['bias']['value'],None)
        for change in ({'status':'unspecified','value':False,'evidence':[]},
                       {'status':'explicit','value':False,'evidence':[]}):
            value=copy.deepcopy(self.value)
            value['method_settings']['paper_choices']['bias']=change
            with self.assertRaises(ValueError):contract(value)

    def test_alignment_retries_wrong_rubric_without_rescaling_scores(self):
        from langgraph_engine.alignment import evaluate_alignment
        from langgraph_engine.services import inventory
        root=self.root/'alignment';(root/'upstream').mkdir(parents=True)
        pipeline.save(root/'upstream-files.json',inventory(root/'upstream'))
        locked=self.root/'locked';locked.mkdir();(locked/'model.py').write_text('# fixture')
        state={'contract':self.value,**{branch:{'locked':str(locked),
               'blueprint':{'source_files':['model.py']}} for branch in ('author','generated')}}
        state['author']['review']={'paper_discrepancies':[{'choice':'layout',
            'description':'PRIVATE-REFERENCE-DETAIL','paper_evidence':['paper p. 1'],
            'author_evidence':['reference/model.py:1']}]}
        self.services.ensure=lambda:None
        good='\n'.join(['Score: [20/20 points]']*5)+'\nScore explanation: The source evidence supports the required model and controlled protocol.'
        low='\n'.join(label+': 24/25' for label in
            ('Overall Structure','Model Details','Training Details','Experimental Integrity'))
        low+='\nScore explanation: Core architecture aligns, with minor source-level differences documented.'
        seen=[]
        def judge(key,text):
            seen.append((key,text))
            return low if key.startswith('alignment-low-format-') else good
        self.services.text_agent=judge
        def docker(d,command,**kwargs):
            stage=command[-1]
            (root/(stage+'.prompt.txt')).write_text('Source evidence for '+stage)
            return SimpleNamespace(returncode=0)
        with patch.object(pipeline.Docker,'run',docker):
            result=evaluate_alignment(self.workflow,state)
        self.assertEqual(result['alignment']['low']['score'],96)
        self.assertEqual([key for key,_ in seen if key.startswith('alignment-low')],
                         ['alignment-low','alignment-low-format-1'])
        low_prompt=next(text for key,text in seen if key=='alignment-low')
        self.assertIn('exactly four categories',low_prompt)
        self.assertIn('author_reference',low_prompt)
        self.assertIn('PRIVATE-REFERENCE-DETAIL',low_prompt)
        self.assertNotIn('PRIVATE-REFERENCE-DETAIL',next(text for key,text in seen if key=='alignment-high'))
        self.assertIn('PRIVATE-REFERENCE-DETAIL',next(text for key,text in seen if key=='alignment-mixed'))
        self.assertNotIn('"rubric":',low_prompt)
        self.assertTrue((root/'low.attempt-0.txt').exists())
        self.services.text_agent=lambda *args:good
        with patch.object(pipeline.Docker,'run',docker),self.assertRaises(ValueError):
            evaluate_alignment(self.workflow,state)
        partial=json.loads((root/'suite-results.json').read_text())
        self.assertEqual(partial['status'],'failed')
        self.assertEqual(set(partial['alignment']),{'high'})

    def test_preflight_catches_missing_sqlite_support_before_running_agents(self):
        from langgraph_engine.cli import main
        output=io.StringIO()
        with patch('pipeline.preflight',return_value={'ready':True}), \
             patch('langgraph_engine.runner.dependency_check',side_effect=RuntimeError('Missing SQLite checkpoint dependency')), \
             patch('sys.stdout',output):
            code=main(['preflight'])
        result=json.loads(output.getvalue())
        self.assertEqual(code,1)
        self.assertFalse(result['ready'])
        self.assertFalse(result['sqlite_checkpoint_ready'])
        self.assertIn('SQLite',result['dependency_error'])

    def test_recorded_image_ids_are_reused_without_rebuilding_mutable_tags(self):
        root=self.root/'image-test';root.mkdir()
        images={key:'sha256:'+key for key in ('runtime','controller','proxy')}
        pipeline.save(root/'images.json',images)
        auth=self.root/'test-auth.json'
        pipeline.save(auth,{'tokens':{'access_token':'test-only'},'auth_mode':'chatgpt'})
        calls=[]
        def docker(d,command,**kwargs):
            calls.append(command)
            if command[:3]==['docker','image','inspect']:
                return SimpleNamespace(returncode=0,stdout=json.dumps([{'Id':command[3]}]))
            return SimpleNamespace(returncode=0,stdout='')
        service=Services(root,self.config,None,self.budgets)
        with patch('langgraph_engine.services.preflight',return_value={'ready':True}), \
             patch('langgraph_engine.services.auth_path',return_value=auth), \
             patch('langgraph_engine.services.build') as build, \
             patch.object(pipeline.Docker,'run',docker),patch.dict(pipeline.IMAGES,dict(pipeline.IMAGES)):
            service.ensure()
            self.assertEqual(pipeline.IMAGES,images)
            build.assert_not_called()
            service.close()
        inspections=[command[3] for command in calls if command[:3]==['docker','image','inspect']]
        self.assertEqual(inspections,list(images.values()))

    def test_training_seed_coverage_selection_and_closed_form_checks(self):
        folder=self.root/'training';(folder/'checkpoints').mkdir(parents=True)
        (folder/'checkpoints/M.pt').write_text('checkpoint')
        blueprint={'inference_files':['checkpoints/M.pt']}
        row={'model':'M','seed':42,'epochs':[{'epoch':1,'learning_rate':.001,'validation_mse':.2},
              {'epoch':2,'learning_rate':.001,'validation_mse':.5}],'selected_epoch':1,'checkpoint':'checkpoints/M.pt'}
        def check(record,protocol=None):
            pipeline.save(folder/'training-evidence.json',{'models':[record]})
            entries=record.get('epochs') or [record]
            log=[{**entry,'event':'epoch' if 'epochs' in record else 'solver',
                  'model':'M','seed':record['seed'],'train_windows':6,'validation_windows':4}
                 for entry in entries]
            (folder.parent/'0-training.log').write_text('\n'.join(json.dumps(x) for x in log)+'\n')
            return validate_training(folder,blueprint,protocol or self.protocol)
        check(row)
        (folder.parent/'0-training.log').write_text('')
        with self.assertRaisesRegex(ValueError,'stdout'):
            validate_training(folder,blueprint,self.protocol)
        check(row)
        text=(folder.parent/'0-training.log').read_text().replace('"train_windows": 6','"train_windows": 5')
        (folder.parent/'0-training.log').write_text(text)
        with self.assertRaisesRegex(ValueError,'coverage'):
            validate_training(folder,blueprint,self.protocol)
        for changed in ({'seed':43},{'selected_epoch':2},{'checkpoint':'other.pt'}):
            with self.assertRaises(ValueError):check({**row,**changed})
        protocol=copy.deepcopy(self.protocol);protocol['training']['optimizer']='OLS'
        check({'model':'M','seed':42,'solver':'OLS','validation_mse':.2,'checkpoint':'checkpoints/M.pt'},protocol)

    def test_descriptive_closed_form_solver_provenance_survives_host_validation(self):
        folder=self.root/'solver-training'/'workspace'
        (folder/'checkpoints').mkdir(parents=True)
        (folder/'checkpoints/M.pt').write_text('checkpoint')
        blueprint={'inference_files':['checkpoints/M.pt']}
        protocol=copy.deepcopy(self.protocol);protocol['training']['optimizer']='OLS'
        def records(solver):
            row={'model':'M','seed':42,'solver':solver,'validation_mse':.2,'checkpoint':'checkpoints/M.pt'}
            pipeline.save(folder/'training-evidence.json',{'models':[row]})
            log={**row,'event':'solver','train_windows':6,'validation_windows':4}
            (folder.parent/'0-training.log').write_text(json.dumps(log)+'\n')
            return row,log
        # These exact descriptions caused the real Paper 3 failure despite
        # approved source. Do not pretend the author's Ridge is unregularized.
        for description in ('sklearn LinearRegression (dense SVD)',
                            'sklearn Ridge(solver=svd, alpha=1e-5, fit_intercept=True, shared channels)',
                            'OLS'):
            with self.subTest(description=description):
                records(description)
                actual=validate_training(folder,blueprint,protocol)
                self.assertEqual(actual['models'][0]['solver'],description)
        for invalid in (None,'','  ',{},'x'*1001):
            records(invalid)
            with self.subTest(invalid=type(invalid).__name__),self.assertRaisesRegex(ValueError,'nonempty solver description'):
                validate_training(folder,blueprint,protocol)
        for mutation in ({'solver':'different solver'},{'seed':43},{'train_windows':5},
                         {'validation_windows':3},{'validation_mse':.3}):
            _,log=records('sklearn LinearRegression (dense SVD)')
            (folder.parent/'0-training.log').write_text(json.dumps({**log,**mutation})+'\n')
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                validate_training(folder,blueprint,protocol)
        records('sklearn LinearRegression (dense SVD)')
        (folder.parent/'0-training.log').write_text('')
        with self.assertRaisesRegex(ValueError,'stdout'):validate_training(folder,blueprint,protocol)
        records('sklearn LinearRegression (dense SVD)')
        (folder/'checkpoints/M.pt').unlink()
        with self.assertRaises(ValueError):validate_training(folder,blueprint,protocol)

    def test_planner_repairs_receive_previous_draft_and_all_feedback(self):
        earlier={'verdict':'repairable','findings':[{'issue':'Earlier correction'}]}
        latest={'verdict':'repairable','findings':[{'issue':'New correction'}]}
        draft=copy.deepcopy(self.value)
        draft['method_settings']['preserved_correction']='candidate standardizes raw training data'
        seen=[]
        def planner(key,text,inputs,*args):
            seen.append(json.loads((inputs/'previous_contract.json').read_text()))
            feedback=json.loads((inputs/'feedback.json').read_text())
            self.assertEqual(feedback['history'],[earlier,latest])
            self.assertEqual(feedback['latest'],latest)
            output=self.root/'planner-output';output.mkdir()
            pipeline.save(output/'contract.json',draft)
            return output
        self.services.agent=planner
        result=self.workflow.plan({'specification':self.specification,'plan_attempt':2,'proposal':draft,
                                   'protocol_review':latest,'planning_feedback':[earlier,latest]})
        self.assertEqual(seen,[draft])
        self.assertEqual(result['proposal']['method_settings']['preserved_correction'],
                         'candidate standardizes raw training data')

    def test_primary_estimator_cannot_be_replaced_by_comparison_baselines(self):
        spec=copy.deepcopy(self.specification)
        spec['targets'][0].update(id='OLS',estimator={'kind':'closed_form','optimizer':'OLS'})
        spec['targets'].append({'id':'Linear','role':'comparison',
            'estimator':{'kind':'iterative','optimizer':'Adam'},
            'support':{'page':1,'quote':'We compare Linear.'}})
        pages=['We introduce the fixture method. We compare Linear.']
        value=copy.deepcopy(self.value)
        value['method_settings']['target_models'][0]['target_id']='Linear'
        with self.assertRaisesRegex(ValueError,'omitting the primary'):
            validate_targets(value,spec,pages)
        # An explicit user request can select a comparison, but never change its estimator.
        validate_targets(value,spec,pages,supplied_models=['M'])
        value['method_settings']['target_models'][0]['target_id']='OLS'
        with self.assertRaisesRegex(ValueError,'changes the selected paper target estimator'):
            validate_targets(value,spec,pages)
        value['protocol']['training']['optimizer']='OLS'
        self.assertEqual(validate_targets(value,spec,pages),value)

    def test_target_selection_requires_grounded_complete_ordered_mapping(self):
        pages=self.services.paper_pages()
        validate_targets(self.value,self.specification,pages)
        for mutate in ('missing','wrong_target','wrong_model','wrong_quote','wrong_role','wrong_estimator'):
            value=copy.deepcopy(self.value);spec=copy.deepcopy(self.specification)
            if mutate=='missing':value['method_settings'].pop('target_models')
            elif mutate=='wrong_target':value['method_settings']['target_models'][0]['target_id']='Invented'
            elif mutate=='wrong_model':value['method_settings']['target_models'][0]['model']='Other'
            elif mutate=='wrong_quote':spec['targets'][0]['support']['quote']='Fabricated evidence'
            elif mutate=='wrong_role':spec['targets'][0]['role']='comparison'
            else:spec['targets'][0]['estimator']['kind']='closed_form'
            with self.subTest(mutate=mutate),self.assertRaises(ValueError):
                validate_targets(value,spec,pages)

    def test_explicit_iterative_optimizer_controls_do_not_replace_closed_form_estimators(self):
        value=copy.deepcopy(self.value)
        value['protocol']['training']['optimizer']='SGD'
        validate_targets(value,self.specification,self.services.paper_pages(),supplied_optimizer='SGD')
        with self.assertRaises(ValueError):
            validate_targets(value,self.specification,self.services.paper_pages())
        spec=copy.deepcopy(self.specification)
        spec['targets'][0]['estimator']={'kind':'closed_form','optimizer':'OLS'}
        with self.assertRaises(ValueError):
            validate_targets(value,spec,self.services.paper_pages(),supplied_optimizer='SGD')

    def test_planner_uses_neutral_schema_and_checks_target_before_execution(self):
        self.config['protocol']=None
        value=copy.deepcopy(self.value)
        value['method_settings'].pop('target_models')
        def planner(key,text,inputs,*args):
            schema=json.loads((inputs/'settings.json').read_text())['protocol_schema']
            self.assertNotIn('DLinear',json.dumps(schema))
            self.assertIn('OLS',schema['training']['optimizer'])
            output=self.root/'bad-target-plan';output.mkdir()
            pipeline.save(output/'contract.json',value)
            return output
        self.services.agent=planner
        result=self.workflow.plan({'specification':self.specification})
        self.assertEqual(result['proposal'],{})
        self.assertIn('paper target mapping',result['error'])
        self.assertEqual(self.trained,[])

    def test_understanding_repairs_missing_target_identity_before_planning(self):
        seen=[]
        def understanding(key,text,inputs,*args):
            seen.append(key)
            value=copy.deepcopy(self.specification)
            if len(seen)==1:value.pop('targets')
            else:self.assertIn('primary and comparison targets',text)
            output=self.root/key;output.mkdir()
            pipeline.save(output/'specification.json',value)
            return output
        self.services.agent=understanding
        self.assertEqual(self.workflow.understand({})['specification'],self.specification)
        self.assertEqual(seen,['understanding','understanding-format-1'])

    def test_workflow_rejects_wrong_target_before_requesting_protocol_approval(self):
        self.config['protocol']=None
        spec=copy.deepcopy(self.specification)
        spec['targets'][0].update(id='OLS',estimator={'kind':'closed_form','optimizer':'OLS'})
        spec['targets'].append({'id':'Linear','role':'comparison',
            'estimator':{'kind':'iterative','optimizer':'Adam'},
            'support':{'page':1,'quote':'We compare Linear.'}})
        self.services.paper_pages=lambda:['We introduce the fixture method. We compare Linear.']
        for target in ('Linear','OLS'):
            value=copy.deepcopy(self.value)
            value['method_settings']['target_models'][0]['target_id']=target
            def planner(key,text,inputs,*args):
                output=self.root/('rejected-'+target);output.mkdir()
                pipeline.save(output/'contract.json',value)
                return output
            self.services.agent=planner
            with self.subTest(target=target):
                state=self.workflow.plan({'specification':spec,'plan_attempt':0 if target=='Linear' else 1})
                self.assertEqual(state['proposal'],{})
                self.assertEqual(self.workflow.verify_protocol(state),{})
                self.assertEqual(self.trained,[])

    def test_understanding_cannot_exhaust_retries_and_silently_plan_without_targets(self):
        calls=[]
        def understanding(key,*args):
            calls.append(key)
            output=self.root/key;output.mkdir()
            value=copy.deepcopy(self.specification);value.pop('targets')
            pipeline.save(output/'specification.json',value)
            return output
        self.services.agent=understanding
        with self.assertRaisesRegex(ValueError,'bounded retries'):
            self.workflow.understand({})
        self.assertEqual(len(calls),self.budgets['repairs']+1)
        self.assertEqual(self.trained,[])

    def test_actionable_inconclusive_reviews_can_repair_before_testing(self):
        value={'verdict':'inconclusive','findings':[{'issue':'Missing stdout',
               'requested_check':'Emit actual epoch logs during training'}]}
        self.assertTrue(can_repair_review(value))
        self.assertFalse(can_repair_review({'verdict':'inconclusive','findings':[],
                                           'unknowns':['Required asset not available']}))
        self.assertFalse(can_repair_review({'verdict':'unsupported','findings':value['findings']}))
        self.assertEqual(self.workflow.route_protocol({'protocol_review':value,'plan_attempt':1}),'plan')
        self.assertEqual(self.workflow.route_protocol({'protocol_review':value,'plan_attempt':2}),'failure')

    def test_failure_retains_reviewer_reasons_and_inconclusive_status(self):
        reason={'verdict':'inconclusive','findings':[{'issue':'Missing evidence'}],'unknowns':['Unknown dependency']}
        value=self.workflow.failure({'generated':{'status':'inconclusive','error':'','review':reason}})
        self.assertEqual(value['status'],'inconclusive')
        self.assertIn('Missing evidence',value['error'])
        self.assertIn('Unknown dependency',value['error'])


if __name__=='__main__':unittest.main()
