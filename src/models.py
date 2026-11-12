"""Fetch or verify exact base-model revisions; never substitute a moving main branch."""
import argparse
import hashlib
import json
import re
from pathlib import Path


def verify(entry,path):
    if path.name!=entry['revision']:
        raise ValueError('Snapshot revision does not match manifest')
    for name,digest in entry.get('file_hashes',{}).items():
        if hashlib.sha256((path/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Pinned metadata mismatch: {entry["model_id"]}/{name}')
    return dict(model_id=entry['model_id'],revision=entry['revision'],snapshot_path=str(path),metadata_files_verified=len(entry.get('file_hashes',{})))


def read_models(readme):
    text = readme.read_text()
    section = text.split('## Models\n', 1)[1].split('\n## ', 1)[0]
    entries = []
    seen = set()
    metadata = json.loads((readme.resolve().parent / 'manifests/tokenizer_manifest.json').read_text())['models']
    hashes = {(e['model_id'], e['revision']): e.get('file_hashes', {}) for e in metadata}
    for line in section.splitlines():
        if 'https://huggingface.co/' not in line:
            continue
        match = re.search(r'https://huggingface\.co/([^/\s]+/[^/\s]+)/tree/([0-9a-f]{40})\)', line)
        if not match:
            raise ValueError('Model links must specify a full 40-character commit')
        model_id, revision = match.groups()
        if model_id in seen:
            raise ValueError(f'Duplicate model in README: {model_id}')
        seen.add(model_id)
        entries.append(dict(model_id=model_id, revision=revision,
                            file_hashes=hashes.get((model_id, revision), {})))
    if not entries:
        raise ValueError('README contains no pinned model links')
    return entries


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--readme',type=Path,default=Path('README.md'),help='README containing the pinned Models table')
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--model',action='append',help='Exact model ID; repeat for multiple models')
    p.add_argument('--download',action='store_true',help='Actually fetch weights; otherwise inspect existing cache only')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();entries=read_models(args.readme)
    requested=set(args.model or [e['model_id'] for e in entries])
    if requested-{e['model_id'] for e in entries}:p.error('Unknown model ID')
    results=[]
    for entry in entries:
        if entry['model_id'] not in requested:continue
        if args.download:
            from huggingface_hub import snapshot_download
            path=Path(snapshot_download(repo_id=entry['model_id'],revision=entry['revision'],cache_dir=str(args.cache)))
        else:path=args.cache/('models--'+entry['model_id'].replace('/','--'))/'snapshots'/entry['revision']
        if not path.is_dir():raise FileNotFoundError(f'Pinned snapshot absent: {path}; use --download after arranging model access')
        results.append(verify(entry,path.resolve()))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(dict(models=results),indent=2)+'\n')
    print(f'Verified {len(results)} pinned model snapshots')

if __name__=='__main__':main()
