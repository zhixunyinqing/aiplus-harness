"""Add the reviewed r15 code as an OCI layer to the existing amd64 image.

This works without a local Docker daemon. Every OCI descriptor, layer hash and
Docker save manifest is recomputed; source image layers are copied verbatim.
"""
import gzip
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / 'upload' / 'harness-r11.tar'
TARGET = ROOT / 'harness-r15.tar'
CHANGED = [
    'contest_submission.py', 'contestlib/decision.py', 'contestlib/memory.py', 'contestlib/runner.py',
    'contestlib/drift.py', 'contestlib/state.py', 'baselines/train.py', 'baselines/model.py', 'baselines/predict.py',
]


def encoded(obj):
    return json.dumps(obj, separators=(',', ':'), ensure_ascii=False).encode()


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def descriptor(blob, kind):
    return {'mediaType': 'application/vnd.oci.' + kind + '.v1+json',
            'digest': 'sha256:' + digest(blob), 'size': len(blob)}


def add(tar, name, data):
    entry = tarfile.TarInfo(name); entry.size = len(data); entry.mode = 0o644
    entry.mtime = 0
    tar.addfile(entry, io.BytesIO(data))


def main():
    with tarfile.open(SOURCE) as old:
        docker_manifest = json.load(old.extractfile('manifest.json'))[0]
        old_config = json.load(old.extractfile(docker_manifest['Config']))
        old_index = json.load(old.extractfile('index.json'))
        nested_name = 'blobs/' + old_index['manifests'][0]['digest'].replace(':', '/')
        nested = json.load(old.extractfile(nested_name))
        image_name = 'blobs/' + nested['manifests'][0]['digest'].replace(':', '/')
        image_manifest = json.load(old.extractfile(image_name))
        assert len(image_manifest['layers']) == len(docker_manifest['Layers'])
        assert old_config['os'] == 'linux' and old_config['architecture'] == 'amd64'
        with io.BytesIO() as raw_buf:
            with tarfile.open(fileobj=raw_buf, mode='w') as layer:
                for relative in CHANGED:
                    add(layer, 'app/' + relative, (ROOT / 'app' / relative).read_bytes())
                for file in sorted((ROOT / 'sdk' / 'contest_harness').glob('*.py')):
                    add(layer, 'app/contest_harness/' + file.name, file.read_bytes())
            raw = raw_buf.getvalue()
        compressed = gzip.compress(raw, compresslevel=9, mtime=0)
        layer_name = 'blobs/sha256/' + digest(compressed)
        old_config['rootfs']['diff_ids'].append('sha256:' + digest(raw))
        old_config['history'].append({'created_by': 'COPY r15/app and contest-harness 1.0.5 /app',
                                      'comment': 'Condition-dependent residuals, historical replay, and cached input schema'})
        old_config['config']['Env'] = [env for env in old_config['config'].get('Env', [])
                                        if not env.startswith('PYTHONDONTWRITEBYTECODE=')]
        old_config['config']['Env'].append('PYTHONDONTWRITEBYTECODE=1')
        config = encoded(old_config)
        config_name = 'blobs/sha256/' + digest(config)
        image_manifest['config'] = descriptor(config, 'image.config')
        image_manifest['layers'].append({'mediaType': 'application/vnd.oci.image.layer.v1.tar+gzip',
                                          'digest': 'sha256:' + digest(compressed),
                                          'size': len(compressed)})
        manifest = encoded(image_manifest)
        manifest_name = 'blobs/sha256/' + digest(manifest)
        nested = {'schemaVersion': 2, 'mediaType': 'application/vnd.oci.image.index.v1+json',
                  'manifests': [{**descriptor(manifest, 'image.manifest'),
                                 'platform': {'architecture': 'amd64', 'os': 'linux'}}]}
        nested_blob = encoded(nested)
        nested_new_name = 'blobs/sha256/' + digest(nested_blob)
        index = {'schemaVersion': 2, 'mediaType': 'application/vnd.oci.image.index.v1+json',
                 'manifests': [{**descriptor(nested_blob, 'image.index'),
                                'annotations': {'io.containerd.image.name': 'docker.io/library/aiplus-harness:r15',
                                                'org.opencontainers.image.ref.name': 'r15'}}]}
        docker_manifest.update(Config=config_name, RepoTags=['aiplus-harness:r15'],
                               Layers=docker_manifest['Layers'] + [layer_name])
        keep = set(docker_manifest['Layers'][:-1])
        with tarfile.open(TARGET, 'w') as output:
            for name in sorted(keep):
                entry = old.getmember(name)
                add(output, name, old.extractfile(entry).read())
            for name, blob in [(layer_name, compressed), (config_name, config),
                               (manifest_name, manifest), (nested_new_name, nested_blob),
                               ('index.json', encoded(index)),
                               ('manifest.json', encoded([docker_manifest])),
                               ('oci-layout', b'{"imageLayoutVersion":"1.0.0"}')]:
                add(output, name, blob)
    size = TARGET.stat().st_size
    print(f'{TARGET}: {size} bytes = {size/1048576:.4f} MiB; layer {len(compressed)} bytes')
    if size > 63 * 1048576:
        raise SystemExit('Archive exceeds 63 MiB')


if __name__ == '__main__':
    main()
