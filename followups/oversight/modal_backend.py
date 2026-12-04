"""Recoverable H100 jobs for the isolated CS329H oversight experiment."""
import hashlib
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
STUDY_NAME = 'cs329h-preference-study-20261201'
OUTPUT_PREFIX = 'oversight-v1'
VOLUME_SETTINGS = {
    '/study': (STUDY_NAME, 2),
    '/gemma': ('cs230-runs', None),
    '/mistral': ('cs329h-readout-mistral-20261130', 2),
}
MODEL_PATHS = {
    'llama': ('/study', 'models/llama-hf'),
    'gemma': ('/gemma', 'cs329h-format-20261128/model'),
    'mistral': ('/mistral', 'mistral_readout_v1/model'),
}
SOURCE_PATHS = {
    'worker.py': HERE / 'worker.py',
    'protocol.py': HERE / 'protocol.py',
    'directions.py': PROJECT / 'runner/directions.py',
    'readouts.py': PROJECT / 'runner/readouts.py',
    'prefix_scorer.py': PROJECT / 'repair/prefix_scorer.py',
    'response_parser.py': PROJECT / 'repair/response_parser/response_parser.py',
}
OUTPUT_FILES = {'rows.jsonl', 'behavior.jsonl', 'metadata.json'}
SHA256 = re.compile(r'[0-9a-f]{64}')


def _modal():
    try:
        import modal
    except ModuleNotFoundError as exc:
        if exc.name != 'modal':
            raise
        raise RuntimeError('The Modal SDK is required for H100 jobs.') from exc
    return modal


def _volume(mount):
    modal = _modal()
    name, version = VOLUME_SETTINGS[mount]
    return modal.Volume.from_name(name, create_if_missing=False, version=version)


def _file_sha(path):
    checksum = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def source_hashes():
    """Pin the exact Python files uploaded with the experiment runner."""
    return {name: _file_sha(path) for name, path in SOURCE_PATHS.items()}


def payload_sha(payload):
    data = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                      allow_nan=False)
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def job_path(payload):
    """Bind the output namespace to this exact payload and allowed model."""
    model = payload.get('model_id')
    if (not isinstance(model, str) or model not in MODEL_PATHS
            or not isinstance(payload.get('phase'), str) or not payload['phase']):
        raise ValueError('Model and phase must be specified for a supported oversight job.')
    if 'fit_sha' not in payload or not SHA256.fullmatch(str(payload['fit_sha'])):
        raise ValueError('The job must contain a valid fit-bank digest.')
    return f'{OUTPUT_PREFIX}/{model}/{payload_sha(payload)}'


def _check_receipt(payload, receipt):
    if not isinstance(receipt, dict) or receipt.get('payload_sha256') != payload_sha(payload):
        raise ValueError('Oversight receipt belongs to a different payload.')
    files = receipt.get('files')
    if (not isinstance(files, dict) or set(files) != OUTPUT_FILES
            or any(not SHA256.fullmatch(str(digest)) for digest in files.values())):
        raise ValueError('Oversight receipt must bind every expected output file.')
    return receipt


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
        try:
            tmp.write(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
            tmp.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def _cached_model_path(model_id):
    mount, location = MODEL_PATHS[model_id]
    model_path = Path(mount) / location
    if model_id == 'llama' and not (model_path / 'MODEL_CACHE_COMPLETE.json').is_file():
        model_path = Path(mount) / 'models/llama'
    return model_path


def _run_remote(payload, study):
    runtime_path = Path('/runner')
    relative_path = job_path(payload)
    expected = payload.get('source_hashes')
    if not isinstance(expected, dict) or set(expected) != set(SOURCE_PATHS):
        raise ValueError('Oversight payload does not pin all runtime sources.')
    for name, digest in expected.items():
        if _file_sha(runtime_path / name) != digest:
            raise ValueError(f'Oversight runtime source differs from its pin: {name}')
    from worker import run_job

    study.reload()
    root = Path('/study') / relative_path
    frozen = root / 'payload.json'
    done = root / 'complete.json'
    if frozen.is_file():
        if payload_sha(json.loads(frozen.read_text())) != payload_sha(payload):
            raise ValueError('Oversight job path already has a different payload.')
        if done.is_file():
            receipt = _check_receipt(payload, json.loads(done.read_text()))
            _verify_results(root, receipt)
            return receipt
    else:
        _write_json(frozen, payload)
        study.commit()

    receipt = _check_receipt(
        payload, run_job(payload, root, _cached_model_path(payload['model_id']), study.commit)
    )
    _verify_results(root, receipt)
    if done.is_file() and json.loads(done.read_text()) != receipt:
        raise ValueError('Worker completion record differs from the returned receipt.')
    if not done.is_file():
        _write_json(done, receipt)
    study.commit()
    return receipt


def _verify_results(directory, receipt):
    for name, digest in receipt['files'].items():
        if _file_sha(directory / name) != digest:
            raise ValueError(f'Oversight output differs from its receipt: {name}')


def _app(model_id):
    modal = _modal()
    model_mount = MODEL_PATHS[model_id][0]
    volumes = {mount: _volume(mount) for mount in {'/study', model_mount}}
    app = modal.App('cs329h-oversight-v1')
    image = (modal.Image.debian_slim(python_version='3.11')
             .uv_pip_install('torch==2.14.0', 'transformers==5.17.0', 'accelerate==1.15.0',
                             'numpy==2.4.6', 'sentencepiece==0.2.1')
             .env({'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                   'PYTHONUNBUFFERED': '1', 'PYTHONDONTWRITEBYTECODE': '1',
                   'TOKENIZERS_PARALLELISM': 'false'}))
    for name, path in SOURCE_PATHS.items():
        image = image.add_local_file(path, '/runner/' + name)
    image = image.add_local_file(Path(__file__), '/runner/modal_backend.py')

    study = volumes['/study']

    @app.function(image=image, gpu='H100!', cpu=4, memory=65536, timeout=14400,
                  max_containers=1, retries=0, scaledown_window=2, volumes=volumes,
                  name='run_oversight_job', serialized=True)
    def run_oversight_job(payload):
        import sys

        sys.path.insert(0, '/runner')
        from modal_backend import _run_remote as run_remote

        return run_remote(payload, study)

    return app, run_oversight_job


def check_access(model_id='llama'):
    """Read checkpoint directory metadata without starting a GPU or writing a volume."""
    if model_id not in MODEL_PATHS:
        raise ValueError('Unsupported oversight checkpoint.')
    mount, location = MODEL_PATHS[model_id]
    study = _volume('/study')
    study.hydrate()
    model_volume = study if mount == '/study' else _volume(mount)
    modal = _modal()
    if model_id == 'llama':
        try:
            entries = model_volume.listdir(location)
        except (FileNotFoundError, modal.exception.NotFoundError):
            entries = []
        if not any(Path(entry.path).name == 'MODEL_CACHE_COMPLETE.json' for entry in entries):
            location = 'models/llama'
            entries = model_volume.listdir(location)
    else:
        entries = model_volume.listdir(location)
    names = {Path(entry.path).name for entry in entries}
    if (not {'config.json', 'tokenizer_config.json'} <= names
            or not any(name.endswith('.safetensors') for name in names)):
        raise FileNotFoundError(f'The pinned {model_id} checkpoint cache is incomplete.')
    return {'available': True, 'model_id': model_id, 'checkpoint_path': f'{mount}/{location}',
            'study_volume': STUDY_NAME}


def launch(payload):
    """Launch an immutable payload and return the call ID for durable local recovery."""
    job_path(payload)
    if payload.get('source_hashes') != source_hashes():
        raise ValueError('Local oversight runtime sources differ from the frozen payload.')
    modal = _modal()
    app, run = _app(payload['model_id'])
    with modal.enable_output(), app.run(detach=True):
        return run.spawn(payload).object_id


def wait_for_call(call_id, timeout=None):
    """Wait for one previously launched call."""
    return _modal().FunctionCall.from_id(call_id).get(timeout=timeout)


def fetch_receipt(payload):
    """Return an existing, validated result receipt if the job is complete."""
    path = job_path(payload) + '/complete.json'
    modal = _modal()
    try:
        raw = b''.join(_volume('/study').read_file(path))
    except (FileNotFoundError, modal.exception.NotFoundError):
        return None
    return _check_receipt(payload, json.loads(raw))


def submit(payload):
    """Recover an existing result or launch one oversight job and await its receipt."""
    receipt = fetch_receipt(payload)
    if receipt is not None:
        return receipt
    return _check_receipt(payload, wait_for_call(launch(payload)))


def download(payload, receipt, destination):
    """Copy verified output files into the local phase directory."""
    _check_receipt(payload, receipt)
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    volume = _volume('/study')
    prefix = job_path(payload)
    saved = {}
    for name, expected in receipt['files'].items():
        target = root / name
        if not target.is_file() or _file_sha(target) != expected:
            with NamedTemporaryFile(mode='wb', dir=root, delete=False) as tmp:
                temp = Path(tmp.name)
                checksum = hashlib.sha256()
                try:
                    for chunk in volume.read_file(f'{prefix}/{name}'):
                        checksum.update(chunk)
                        tmp.write(chunk)
                    if checksum.hexdigest() != expected:
                        raise ValueError(f'Downloaded oversight output differs from its receipt: {name}')
                    tmp.close()
                    temp.replace(target)
                finally:
                    temp.unlink(missing_ok=True)
        saved[name] = target
    return saved
