"""Verify and extract bundled inputs or external dataset and adapter archives."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

def unpack(root, output, manifest_path='manifests/replay_manifest.json'):
    manifest = json.loads((root/manifest_path).read_text())
    archive = root/manifest['archive']
    if hashlib.sha256(archive.read_bytes()).hexdigest() != manifest['sha256']:
        raise ValueError('Replay archive checksum mismatch')
    expected = {x['path']: x for x in manifest['files']}
    output.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, 'r:gz') as tar:
        members = tar.getmembers()
        if len(members) != len(expected) or {m.name for m in members} != set(expected):
            raise ValueError('Archive members differ from manifest')
        for member in members:
            rel = Path(member.name)
            if rel.is_absolute() or '..' in rel.parts or not member.isfile():
                raise ValueError('Unsafe archive member')
            data = tar.extractfile(member).read()
            if hashlib.sha256(data).hexdigest() != expected[member.name]['sha256']:
                raise ValueError(f'Invalid replay member: {member.name}')
            target = output/rel
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists() and target.read_bytes() != data:
                raise ValueError(f'Refusing to overwrite changed replay file: {target}')
            target.write_bytes(data)
    return len(expected)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def restore(archive,record,output):
    if sha(archive)!=record['sha256']:raise ValueError('Archive hash mismatch')
    output=output.resolve();expected={r['path']:r for r in record['files']};seen=set()
    with tarfile.open(archive,'r|gz') as tar:
        for member in tar:
            rel=Path(member.name)
            if not member.isfile() or rel.is_absolute() or '..' in rel.parts or member.name not in expected or member.name in seen:
                raise ValueError('Unexpected or unsafe archive member')
            ref=expected[member.name]
            if member.size!=ref['bytes']:raise ValueError('Wrong member size')
            target=output/Path(*(part.replace('explainet', 'diroex').replace('scope_training', 'diroex_training').replace('scope_sft', 'diroex_sft') for part in rel.parts));target.resolve().relative_to(output)
            if target.exists():
                if sha(target)!=ref['sha256']:raise ValueError(f'Refusing to overwrite changed file: {rel}')
                seen.add(member.name);continue
            target.parent.mkdir(parents=True,exist_ok=True)
            partial=target.with_name(target.name+'.diroex-partial');digest=hashlib.sha256()
            with tar.extractfile(member) as source,partial.open('xb') as dest:
                for block in iter(lambda:source.read(4*1024*1024),b''):
                    digest.update(block);dest.write(block)
            if digest.hexdigest()!=ref['sha256']:
                partial.unlink();raise ValueError(f'Member hash mismatch: {rel}')
            partial.rename(target);seen.add(member.name)
    if seen!=set(expected):raise ValueError('Missing archive members')
    return len(seen)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    bundled = commands.add_parser('unpack', help='Extract bundled generation or scoring inputs')
    bundled.add_argument('--root', type=Path, default=Path('.'))
    bundled.add_argument('--kind', choices=['generation', 'scores'], default='generation')
    bundled.add_argument('--output', type=Path, required=True)
    external = commands.add_parser('restore', help='Restore external archives using their manifest')
    external.add_argument('--manifest', type=Path, required=True)
    external.add_argument('--archives', type=Path, required=True)
    external.add_argument('--output', type=Path, required=True)
    external.add_argument('--archive', action='append', help='Archive basename; repeat to select several')
    args = parser.parse_args()
    if args.command == 'unpack':
        manifest = ('manifests/generation_inputs_manifest.json' if args.kind == 'generation'
                    else 'manifests/replay_manifest.json')
        count = unpack(args.root.resolve(), args.output.resolve(), manifest)
        print(f'Verified and unpacked {count} files into {args.output}')
        return
    manifest = json.loads(args.manifest.read_text())
    if manifest['status'] != 'complete':
        parser.error('Archive manifest is not complete')
    names = {record['archive'] for record in manifest['archives']}
    selected = set(args.archive or names)
    if selected - names:
        parser.error('Unknown archive name')
    total = 0
    for record in manifest['archives']:
        if record['archive'] in selected:
            total += restore(args.archives/record['archive'], record, args.output)
    print(f'Restored and verified {total} files')


if __name__ == '__main__':
    main()
