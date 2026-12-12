#!/usr/bin/env python3
"""Freeze explicit Torch cases and execute a role without claiming ATK acceptance.

Only trusted, semantically bound case files are executable. Discovery records with
missing parameters are rejected. Torch is imported only by prepare/execute.
"""
import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time


DTYPE_BYTES = {'bool': 1, 'uint8': 1, 'int8': 1, 'int16': 2, 'int32': 4,
               'int64': 8, 'float16': 2, 'bfloat16': 2, 'float32': 4,
               'float64': 8, 'complex32': 4, 'complex64': 8, 'complex128': 16}
GOLDEN = {'float16': 'float32', 'bfloat16': 'float32', 'complex32': 'complex64'}
GENERATORS = {'zeros', 'ones', 'normal', 'uniform', 'randint', 'values'}


def read(path):
    def duplicate(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate JSON key: ' + key)
            result[key] = value
        return result
    def invalid(value):
        raise ValueError('Nonfinite JSON input: ' + value)
    return json.loads(Path(path).read_text(encoding='utf-8-sig'),
                      object_pairs_hook=duplicate, parse_constant=invalid)


def sha(path):
    with Path(path).open('rb') as stream:
        value = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
        return value.hexdigest()


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')


def tensor_bytes(item):
    dtype = item.get('dtype', '').removeprefix('torch.')
    shape = item.get('shape')
    if dtype not in DTYPE_BYTES or not isinstance(shape, list):
        raise ValueError('Each tensor needs a supported dtype and shape list')
    if any(type(dim) is not int or dim < 0 for dim in shape):
        raise ValueError('Shape dimensions must be nonnegative integers')
    generator = item.get('generator', {})
    if generator.get('distribution') not in GENERATORS:
        raise ValueError('Each tensor needs an explicit supported generator distribution')
    if type(generator.get('seed')) is not int:
        raise ValueError('Each generator needs an explicit integer seed')
    if item.get('binding', 'positional') not in {'positional', 'keyword'}:
        raise ValueError('Input binding must be positional or keyword')
    if item.get('binding') == 'keyword' and not item.get('name'):
        raise ValueError('Keyword input needs name')
    return math.prod(shape) * DTYPE_BYTES[dtype]


def validate(data, max_bytes):
    cases = data.get('cases') if isinstance(data, dict) else None
    if not isinstance(cases, list) or not cases:
        raise ValueError('Input needs a nonempty cases list')
    identifiers = set()
    for case in cases:
        uid = case.get('case_id')
        if not isinstance(uid, str) or not uid or uid in identifiers or '/' in uid or '\\' in uid or uid in {'.', '..'}:
            raise ValueError('case_id must be a unique filename component')
        identifiers.add(uid)
        operator = case.get('operator', '')
        if not operator.startswith(('torch.', 'torch_npu.', 'aten::')) or any(p.startswith('__') for p in operator.split('.')):
            raise ValueError('operator must be an explicit Torch callable path, not dispatcher shorthand')
        if case.get('missing_parameters'):
            raise ValueError(uid + ': missing_parameters must be resolved before execution')
        if case.get('readiness') == 'NEEDS_BINDING':
            raise ValueError(uid + ': NEEDS_BINDING must be resolved before execution')
        if not isinstance(case.get('attrs', {}), dict):
            raise ValueError('attrs must be an object')
        if not isinstance(case.get('inputs'), list) or not case['inputs']:
            raise ValueError('inputs must contain explicit tensor descriptors')
        phase = case.get('phase', 'forward')
        if phase not in {'forward', 'forward_backward'}:
            raise ValueError('phase must be forward or forward_backward')
        if phase == 'forward_backward' and not case.get('upstream'):
            raise ValueError(uid + ': backward requires explicit frozen upstream descriptors')
        size = sum(tensor_bytes(x) for x in case['inputs'] + case.get('upstream', []))
        if size > max_bytes:
            raise ValueError(uid + ': frozen tensors exceed max-bytes; shapes are not reduced')
        keyword_names = [x['name'] for x in case['inputs'] if x.get('binding') == 'keyword']
        if len(keyword_names) != len(set(keyword_names)) or set(keyword_names) & case.get('attrs', {}).keys():
            raise ValueError('Duplicate tensor keyword or collision with attrs')
    return cases


def preflight(device, command):
    if device.split(':')[0] == 'cpu':
        return {'device': device, 'required': False}
    if device.split(':')[0] not in {'cuda', 'npu'}:
        raise ValueError('device must be cpu, cuda[:index], or npu[:index]')
    if not isinstance(command, list) or not command or not all(isinstance(x, str) and x for x in command):
        raise ValueError('GPU/NPU execution requires --preflight-json argv for resource/lease verification')
    done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, timeout=60, check=False)
    if done.returncode:
        raise ValueError('Resource preflight failed; no Torch/device import or workload started')
    return {'device': device, 'required': True, 'argv': command, 'exit_code': 0}


def load_torch(device='cpu'):
    torch = importlib.import_module('torch')
    if device.startswith('npu'):
        importlib.import_module('torch_npu')
    return torch


def resolve(operator, torch):
    # These paths select callables; no source string is evaluated or imported.
    if operator.startswith('aten::'):
        parts = operator[len('aten::'):].split('.')
        target = torch.ops.aten
    elif operator.startswith('torch.ops.aten.'):
        parts = operator[len('torch.ops.aten.'):].split('.')
        target = torch.ops.aten
    elif operator.startswith('torch.nn.functional.'):
        parts = operator[len('torch.nn.functional.'):].split('.')
        target = torch.nn.functional
    elif operator.startswith('torch.Tensor.'):
        parts = operator[len('torch.Tensor.'):].split('.')
        target = torch.Tensor
    elif operator.startswith('torch_npu.'):
        parts = operator[len('torch_npu.'):].split('.')
        target = importlib.import_module('torch_npu')
    elif operator.startswith('torch.'):
        parts = operator[len('torch.'):].split('.')
        target = torch
    else:
        raise ValueError('Unsupported operator namespace')
    if any(not part or part.startswith('__') for part in parts):
        raise ValueError('Invalid callable path')
    for part in parts:
        target = getattr(target, part)
    if not callable(target):
        raise ValueError('Resolved object is not callable')
    return target


def generate(item, torch):
    dtype = getattr(torch, item['dtype'].removeprefix('torch.'))
    cfg = item['generator'];shape = item['shape']
    rng = torch.Generator(device='cpu').manual_seed(cfg['seed'])
    mode = cfg['distribution']
    if mode == 'zeros':
        return torch.zeros(shape, dtype=dtype)
    if mode == 'ones':
        return torch.ones(shape, dtype=dtype)
    if mode == 'values':
        return torch.tensor(cfg['values'], dtype=dtype).reshape(shape)
    if mode == 'randint':
        return torch.randint(cfg['low'], cfg['high'], shape, generator=rng, dtype=dtype)
    if not dtype.is_floating_point:
        raise ValueError('normal/uniform generator supports real floating tensors only')
    if mode == 'normal':
        value = torch.randn(shape, generator=rng) * cfg.get('stddev', 1) + cfg.get('mean', 0)
    else:
        value = torch.rand(shape, generator=rng) * (cfg['high'] - cfg['low']) + cfg['low']
    return value.to(dtype)


def prepare(data, out, max_bytes):
    cases = validate(data, max_bytes)
    out = Path(out)
    if out.exists():
        raise ValueError('Output must be a new directory')
    torch = load_torch()
    out.mkdir(parents=True)
    manifest = {'schema_version': 1, 'execution_engine': 'torch', 'cases': []}
    for case in cases:
        payload = {'inputs': [generate(x, torch) for x in case['inputs']],
                   'upstream': [generate(x, torch) for x in case.get('upstream', [])]}
        path = out / (case['case_id'] + '.pt')
        torch.save(payload, path)
        manifest['cases'].append({**case, 'fixture_file': path.name, 'fixture_sha256': sha(path),
                                  'input_source': case.get('source_kind', 'generic')})
    write(out / 'manifest.json', manifest)
    return manifest


def leaves(tree, torch, path='output'):
    if isinstance(tree, torch.Tensor):
        return [(path, tree)]
    if isinstance(tree, (tuple, list)):
        return [leaf for i, item in enumerate(tree) for leaf in leaves(item, torch, path + '.' + str(i))]
    if isinstance(tree, dict):
        return [leaf for key, item in tree.items() for leaf in leaves(item, torch, path + '.' + str(key))]
    if tree is None or isinstance(tree, (str, bool, int, float)):
        return []
    raise ValueError('Unsupported output structure: ' + type(tree).__name__)


def json_values(tensor):
    values = tensor.reshape(-1).tolist()
    def value(x):
        if isinstance(x, complex):
            return {'real': value(x.real), 'imag': value(x.imag)}
        if isinstance(x, float) and not math.isfinite(x):
            return 'NaN' if math.isnan(x) else 'Infinity' if x > 0 else '-Infinity'
        return x
    return [value(x) for x in values]


def execute(manifest_path, case_id, role, device, out, command, max_bytes):
    gate = preflight(device, command)
    manifest_path = Path(manifest_path).resolve()
    data = read(manifest_path)
    cases = validate(data, max_bytes)
    matching = [x for x in cases if x['case_id'] == case_id]
    if len(matching) != 1:
        raise ValueError('Unknown case_id')
    case = matching[0]
    fixture = (manifest_path.parent / case['fixture_file']).resolve()
    if manifest_path.parent not in fixture.parents or sha(fixture) != case['fixture_sha256']:
        raise ValueError('Fixture path or SHA256 mismatch')
    out = Path(out)
    if out.exists():
        raise ValueError('Output must be a new directory')
    torch = load_torch(device)
    payload = torch.load(fixture, map_location='cpu', weights_only=True)
    args = [];kwargs = dict(case.get('attrs', {}));operands = [];inputs = []
    def transfer(value, description, name):
        original = str(value.dtype).removeprefix('torch.')
        expected = description['dtype'].removeprefix('torch.')
        if original != expected or list(value.shape) != description['shape']:
            raise ValueError('Frozen tensor dtype/shape mismatch')
        promote = role == 'golden' and case.get('api_type', 'floating') == 'floating'
        target = GOLDEN.get(original, original) if promote else original
        result = value.to(dtype=getattr(torch, target), device=device).detach()
        if description.get('requires_grad'):
            result.requires_grad_(True)
        operands.append({'name': name, 'source_dtype': original, 'actual_dtype': target,
                         'verified_before_call': True})
        return result
    for i, (value, description) in enumerate(zip(payload['inputs'], case['inputs'])):
        value = transfer(value, description, description.get('name', str(i)))
        inputs.append(value)
        if description.get('binding') == 'keyword':
            kwargs[description['name']] = value
        else:
            args.append(value)
    if len(payload['inputs']) != len(case['inputs']):
        raise ValueError('Frozen input count mismatch')
    upstream = [transfer(x, d, 'upstream.' + str(i)) for i, (x, d) in
                enumerate(zip(payload['upstream'], case.get('upstream', [])))]
    if len(payload['upstream']) != len(case.get('upstream', [])):
        raise ValueError('Frozen upstream count mismatch')
    operator = case.get('reference_operator', case['operator']) if role != 'candidate' else case['operator']
    function = resolve(operator, torch)
    out.mkdir(parents=True)
    record = {'case_id': case_id, 'execution_engine': 'torch', 'atk_status': 'NOT_RUN',
              'role': role, 'device': device, 'operator': operator,
              'fixture_sha256': case['fixture_sha256'], 'torch_version': torch.__version__,
              'preflight': gate, 'operands': operands, 'formal_status': 'BLOCKED',
              'function_status': 'MEASURED', 'status': 'RUNNING'}
    started = time.time()
    try:
        result = function(*args, **kwargs)
        outputs = leaves(result, torch)
        if case.get('phase') == 'forward_backward':
            differentiable = [(name, x) for name, x in outputs if x.requires_grad]
            if len(differentiable) != len(upstream):
                raise ValueError('Differentiable output/upstream count mismatch')
            for (_, value), grad in zip(differentiable, upstream):
                if value.shape != grad.shape:
                    raise ValueError('Frozen upstream/output shape mismatch')
            torch.autograd.backward([x for _, x in differentiable], upstream)
            outputs += [('input_grad.' + str(i), x.grad) for i, x in enumerate(inputs) if x.requires_grad and x.grad is not None]
        if device.startswith('cuda'):
            torch.cuda.synchronize()
        elif device.startswith('npu'):
            torch.npu.synchronize()
        saved = {name: value.detach().cpu() for name, value in outputs}
        torch.save(saved, out / 'outputs.pt')
        record.update(status='COMPLETED', output_sha256=sha(out / 'outputs.pt'),
                      none_input_gradients=[i for i, value in enumerate(inputs)
                                            if value.requires_grad and value.grad is None],
                      outputs=[{'output_name': name, 'dtype': str(value.dtype).removeprefix('torch.'),
                                'shape': list(value.shape), 'values': json_values(value)}
                               for name, value in saved.items()])
    except Exception as error:
        record.update(status='ERROR', error_type=type(error).__name__, error=str(error))
    record['elapsed_host_seconds'] = time.time() - started
    record['measurement_scope'] = 'execution evidence only; not a performance benchmark'
    write(out / 'execution.json', record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['validate', 'prepare', 'execute'])
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--case-id')
    parser.add_argument('--role', choices=['candidate', 'peer', 'golden'])
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--preflight-json', help='JSON argv of approved device-idle/lease checker')
    parser.add_argument('--max-bytes', type=int, default=256 * 1024 * 1024)
    args = parser.parse_args()
    try:
        if args.max_bytes <= 0:
            raise ValueError('max-bytes must be positive')
        if args.mode == 'validate':
            cases = validate(read(args.source), args.max_bytes)
            print(json.dumps({'cases': len(cases), 'status': 'VALID', 'operator_calls': 0}))
            return 0
        if args.out is None:
            raise ValueError('--out is required')
        if args.mode == 'prepare':
            result = prepare(read(args.source), args.out, args.max_bytes)
        else:
            if not args.case_id or not args.role:
                raise ValueError('--case-id and --role are required')
            result = execute(args.source, args.case_id, args.role, args.device, args.out,
                             json.loads(args.preflight_json) if args.preflight_json else None, args.max_bytes)
        print(json.dumps({'status': result.get('status', 'PREPARED'), 'out': str(args.out)}))
        return 1 if result.get('status') == 'ERROR' else 0
    except (ValueError, OSError, ImportError, subprocess.SubprocessError) as error:
        print(str(error), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
