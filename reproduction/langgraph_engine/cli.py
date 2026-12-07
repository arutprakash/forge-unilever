"""Opt-in CLI. Parsing/planning never invokes agents or training."""
import argparse
import json
from pathlib import Path
import sys

from configuration import from_inputs,load_config
from audit import verify_run
from .contracts import ADAPTERS
from .runner import DEFAULT_BUDGETS


def main(argv=None):
    parser=argparse.ArgumentParser(description='Separate LangGraph reproduction engine; legacy remains the default.')
    parser.add_argument('command',nargs='?',default='run',choices=['run','plan','preflight','build','verify','export','benchmark','recheck','improve'])
    parser.add_argument('--paper',type=Path);parser.add_argument('--dataset',type=Path)
    parser.add_argument('--author-repo');parser.add_argument('--author-ref',default='HEAD')
    parser.add_argument('--protocol',type=Path);parser.add_argument('--config',type=Path)
    parser.add_argument('--output-root',type=Path);parser.add_argument('--experiment')
    parser.add_argument('--model',help='Optional Codex model; specify explicitly for reproducible comparisons')
    parser.add_argument('--run-id');parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--resume',type=Path,help='Resume an interrupted LangGraph run with identical flags')
    parser.add_argument('--release',type=Path,help='Reviewed orchestration-checks release JSON')
    parser.add_argument('--mode',choices=['controlled','published'],default='controlled')
    parser.add_argument('--phase',choices=['development','validation','heldout'],default='development')
    parser.add_argument('--benchmark-suite',choices=['none','autoreproduce'],default='none')
    parser.add_argument('--no-export',action='store_true')
    parser.add_argument('--budgets',type=Path,help='JSON containing all frozen budget fields')
    parser.add_argument('--campaign',type=Path,help='Development-only improvement campaign JSON')
    args=parser.parse_args(argv)
    if args.command=='verify':
        if not args.run_dir:parser.error('verify requires --run-dir')
        print(json.dumps(verify_run(args.run_dir),indent=2));return 0
    if args.command=='export':
        if not args.run_dir:parser.error('export requires --run-dir')
        from .runner import export
        print(export(args.run_dir));return 0
    if args.command=='recheck':
        if not args.run_dir:parser.error('recheck requires --run-dir')
        from .runner import recheck
        recheck(args.run_dir,args.model,args.no_export);return 0
    if args.command=='benchmark':
        if not args.run_dir:parser.error('benchmark requires --run-dir')
        from .runner import benchmark
        benchmark(args.run_dir,args.model);return 0
    if args.command=='improve':
        if not args.campaign or not args.model:parser.error('improve requires --campaign and explicit --model')
        from .improvement import improve
        improve(args.campaign,args.model,args.resume);return 0
    if args.command=='preflight':
        from pipeline import preflight
        import importlib.util
        value=preflight()
        value['langgraph_installed']=importlib.util.find_spec('langgraph') is not None
        value['numpy_installed']=importlib.util.find_spec('numpy') is not None
        try:
            from .runner import dependency_check
            dependency_check()
            value['sqlite_checkpoint_ready']=True
        except RuntimeError as exc:
            value['sqlite_checkpoint_ready']=False
            value['dependency_error']=str(exc)
        value['ready']=value['ready'] and value['langgraph_installed'] and value['numpy_installed'] and value['sqlite_checkpoint_ready']
        print(json.dumps(value,indent=2));return 0 if value['ready'] else 1
    if args.config:
        if any((args.paper,args.dataset,args.author_repo,args.protocol)):parser.error('Use --config or the three input flags')
        config=load_config(args.config.resolve())
        if args.output_root:config['output_root']=str(args.output_root.resolve())
    else:
        if not all((args.paper,args.dataset,args.author_repo)):parser.error('--paper, --dataset and --author-repo required')
        config=from_inputs(args.paper,args.dataset,args.author_repo,args.protocol,args.output_root,args.experiment,args.author_ref)
    if args.command=='plan':
        print(json.dumps({'engine':'langgraph','mode':args.mode,'phase':args.phase,'config':config,
            'adapters':ADAPTERS,'budgets':json.loads(args.budgets.read_text()) if args.budgets else DEFAULT_BUDGETS,
            'graphs':['reproduction: understand/plan/verify/freeze/branch review+training loops/sealed test/replay/results/alignment/report/export',
                      'improvement: development failure analysis/generalization/change verification/paired validation/release'],
            'planning_only':True,'explicit_model_recommended':True,
            'checkpoint_store':'SQLite outside sealed run; explicit branch-local contexts',
            'implementation_status':'experimental; host regression tests and Paper 1 runtime validation documented in README'},indent=2));return 0
    if args.command=='build':
        from pipeline import build
        build(config);return 0
    from .runner import run
    run(config,args.model,args.run_id,args.resume,args.release,
        json.loads(args.budgets.read_text()) if args.budgets else DEFAULT_BUDGETS,
        args.mode,args.phase,args.benchmark_suite,args.no_export)
    return 0


def cli(argv=None):
    try:return main(argv)
    except (ValueError,RuntimeError,OSError,KeyError,TypeError,ImportError) as exc:
        print(f'forge langgraph: {exc}',file=sys.stderr);return 1
