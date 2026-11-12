"""Run a preserved DiRoEx pipeline with explicit data and working directories."""
import argparse
import hashlib
import shutil
import json
import os
from pathlib import Path
import runpy
import sys

COMMANDS = ('student_training','student_answers','log_injection','field_ablation',
            'teacher_regeneration','llama_targets','evaluation','human_check','bertscore_native')


def validate_manifest(work):
    manifest = json.loads((work/'tokenizer_manifest.json').read_text())
    for entry in manifest['models']:
        path = Path(entry['snapshot_path'])
        if not path.is_dir() or path.name != entry['revision']:
            raise ValueError(f'Missing or unpinned model snapshot for {entry["model_id"]}: {path}')
    return manifest


def launch(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('script', choices=COMMANDS)
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    work, data = args.work.resolve(), args.data_root.resolve()
    if not work.is_dir() or not data.is_dir():
        parser.error('Working directory and data root must already exist; see prepare command.')
    os.environ['DIROEX_RUN_ROOT'], os.environ['DIROEX_DATA_ROOT'] = str(work), str(data)
    package = Path(__file__).resolve().parent
    sys.path[:0] = [str(package/'experiments'),str(package/'prompting')]
    if args.script == 'field_ablation' and '--help' in args.arguments:
        print('Build field ablations from WORK/injections.jsonl and pinned tokenizers; writes new files to WORK.')
        return
    manifest_commands = {'student_training', 'student_answers', 'log_injection', 'field_ablation', 'teacher_regeneration', 'llama_targets'}
    if '--help' not in args.arguments and args.script in manifest_commands:
        manifest = validate_manifest(work)
        if args.script == 'student_answers' and 'student' in args.arguments:
            # Do not append to an existing run under changed prompts or a different adapter.
            check_resume(args.arguments, manifest)
    sys.argv = [args.script, *args.arguments]
    runpy.run_path(str(package/'experiments'/f'{args.script}.py'),run_name='__main__')


def check_resume(arguments, manifest):
    import hashlib
    if '--output' not in arguments:
        return
    output = Path(arguments[arguments.index('--output')+1])
    if not (output/'answers.jsonl').exists():
        return
    report = json.loads((output/'report.json').read_text())
    index = int(arguments[arguments.index('--model-index')+1])
    entry = manifest['models'][index]
    if (report['model_id'], report['revision']) != (entry['model_id'], entry['revision']):
        raise ValueError('Resume rejected: base model or revision changed')
    start = arguments.index('--prompts')+1
    paths=[]
    for arg in arguments[start:]:
        if arg.startswith('--'):
            break
        paths.append(Path(arg))
    current = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    if current != report['prompts']:
        raise ValueError('Resume rejected: prompt files differ from original report')
    expected = [json.loads(line)['id'] for path in paths for line in path.open()]
    existing = [json.loads(line)['id'] for line in (output/'answers.jsonl').open()]
    if len(expected) != len(set(expected)) or len(existing) != len(set(existing)) or not set(existing) <= set(expected):
        raise ValueError('Resume rejected: duplicate or unexpected answer IDs')
    adapter = arguments[arguments.index('--adapter')+1]
    if adapter != report['adapter']:
        raise ValueError('Resume rejected: adapter changed')
    if adapter != 'none':
        digest = hashlib.sha256((Path(adapter)/'adapter_model.safetensors').read_bytes()).hexdigest()
        if digest != report['adapter_sha256']:
            raise ValueError('Resume rejected: adapter weights changed')



def runtime_paths():
    """Resolve paths when an experiment starts, after launch sets its environment."""
    package = Path(__file__).resolve().parent
    return (Path(os.environ.get('DIROEX_RUN_ROOT', 'outputs/run')).resolve(),
            Path(os.environ.get('DIROEX_DATA_ROOT', 'data/raw')).resolve(),
            package/'prompting')

def prepare(argv):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'))
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--model-cache',type=Path,required=True,help='Hugging Face hub cache directory')
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--plan',type=Path,help='Existing frozen plan; otherwise use student_training plan')
    args=p.parse_args(argv)
    if args.work.exists():
        p.error('Use a new working directory to preserve existing plans and outputs')
    if not args.dataset.is_dir():
        p.error('Dataset directory does not exist')
    source=args.root/'manifests/tokenizer_manifest.json'
    manifest=json.loads(source.read_text())
    for entry in manifest['models']:
        path=args.model_cache/('models--'+entry['model_id'].replace('/','--'))/'snapshots'/entry['revision']
        if not path.is_dir():
            p.error(f'Missing pinned snapshot: {path}')
        entry['snapshot_path']=str(path.resolve())
    plan=None
    if args.plan:
        plan=json.loads(args.plan.read_text())
        plan['dataset']=str(args.dataset.resolve())
        plan['relocation_source_sha256']=hashlib.sha256(args.plan.read_bytes()).hexdigest()
    args.work.mkdir(parents=True)
    (args.work/'tokenizer_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    shutil.copyfile(args.root/'manifests/campaign_exposure_20261006.json',args.work/'campaign_exposure_20261006.json')
    if plan:
        (args.work/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print(args.work)



def main():
    parser = argparse.ArgumentParser(description='Prepare paths or launch a DiRoEx experiment.')
    parser.add_argument('command', choices=['prepare', 'launch'])
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    {'prepare': prepare, 'launch': launch}[args.command](args.arguments)


if __name__ == '__main__':
    main()
