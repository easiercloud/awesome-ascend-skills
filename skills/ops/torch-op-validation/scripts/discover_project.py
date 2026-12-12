#!/usr/bin/env python3
"""Read profiler calls and source references without importing project code.

Discovery does not execute operators. Static call sites are candidates, not proof
of a particular dynamic dispatch. Model-shape cases explicitly use constructed
values and contiguous layout; parameter-dependent calls remain unbound.
"""
import argparse
import ast
import collections
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import re
import sqlite3


PREFIXES = ('aten::', 'npu::', 'torch_npu::', 'c10d::', '_c10d_functional::')
DTYPES = {'float': 'float32', 'double': 'float64', 'c10::BFloat16': 'bfloat16',
          'c10::Half': 'float16', 'long int': 'int64', 'int': 'int32', 'bool': 'bool',
          'signed char': 'int8', 'unsigned char': 'uint8', 'short int': 'int16',
          'float32': 'float32', 'float16': 'float16', 'bfloat16': 'bfloat16',
          'int64': 'int64', 'int32': 'int32', 'float64': 'float64'}
UNARY = {'abs', 'neg', 'exp', 'log', 'sqrt', 'rsqrt', 'reciprocal', 'sigmoid',
         'tanh', 'sin', 'cos', 'ceil', 'floor', 'trunc', 'detach',
         'zero_', 'isfinite', 'isnan', 'isinf'}
SKIP = {'.git', '.venv', 'venv', '__pycache__', 'node_modules', 'checkpoints'}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def literal(node):
    try:
        value = ast.literal_eval(node)
        json.dumps(value, allow_nan=False)
        return {'recorded': True, 'value': value}
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return {'recorded': False, 'expression': ast.unparse(node)}


def source_index(code):
    """Return matching candidates and namespaces with Torch registration evidence."""
    calls = collections.defaultdict(list)
    namespaces = set()
    files, errors = [], []
    paths = []
    if code.is_file():
        paths = [code]
    else:
        for root, dirs, names in os.walk(code):
            dirs[:] = sorted(d for d in dirs if d not in SKIP and not d.startswith('.'))
            paths.extend(Path(root) / n for n in sorted(names) if Path(n).suffix in {'.py', '.cpp', '.cc', '.h'})
    for path in paths:
        raw = path.read_text(encoding='utf-8', errors='replace')
        files.append({'path': str(path.resolve()), 'sha256': digest(path)})
        namespaces.update(re.findall(r'TORCH_LIBRARY(?:_FRAGMENT)?\s*\(\s*(\w+)\s*,', raw))
        if path.suffix != '.py':
            continue
        try:
            tree = ast.parse(raw, filename=str(path))
        except SyntaxError as error:
            errors.append({'path': str(path), 'line': error.lineno, 'reason': str(error)})
            continue
        aliases = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for n in node.names:
                    aliases[n.asname or n.name.split('.')[0]] = n.name if n.asname else n.name.split('.')[0]
            elif isinstance(node, ast.ImportFrom) and node.module:
                for n in node.names:
                    aliases[n.asname or n.name] = node.module + '.' + n.name

        def qualified(node):
            if isinstance(node, ast.Name):
                return aliases.get(node.id, node.id)
            if isinstance(node, ast.Attribute):
                return qualified(node.value) + '.' + node.attr
            return ''

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = qualified(node.func)
            if name in {'torch.library.Library', 'torch.library.custom_op', 'torch.library.define'} and node.args:
                first = literal(node.args[0])
                if first.get('recorded') and isinstance(first['value'], str):
                    namespaces.add(first['value'].split('::')[0])
            if not name.startswith(('torch.', 'torch_npu.')):
                continue
            # The basename association intentionally does not bind dynamic inputs.
            calls[name.rsplit('.', 1)[-1]].append({
                'path': str(path.resolve()), 'line': node.lineno, 'call': name,
                'args': [literal(a) for a in node.args],
                'kwargs': {k.arg or '**kwargs': literal(k.value) for k in node.keywords},
                'binding': 'static_candidate_not_bound_to_profile'})
    return dict(calls), namespaces, files, errors


def parse_inputs(dtypes, shapes):
    ds = re.split(r';\s*', dtypes or '')
    ss = re.split(r';\s*', shapes or '')
    result = []
    for i, dtype in enumerate(ds):
        shape = ss[i].strip() if i < len(ss) else None
        if dtype in DTYPES:
            try:
                dims = [] if shape == '' else [int(x) for x in shape.split(',')]
                if any(d < 0 for d in dims):
                    raise ValueError('negative dimension')
            except (ValueError, AttributeError):
                dims = None
            result.append({'position': i, 'kind': 'tensor', 'dtype': DTYPES[dtype], 'shape': dims})
        else:
            result.append({'position': i, 'kind': dtype or 'unknown', 'value': None, 'recorded': False})
    return result


def db_events(path):
    resolved = path.resolve()
    source_path = str(resolved)
    connection = sqlite3.connect(resolved.as_uri() + '?mode=ro', uri=True)
    try:
        columns = {x[1] for x in connection.execute('PRAGMA table_info(PYTORCH_API)')}
        if not {'name', 'inputDtypes', 'inputShapes', 'type'} <= columns:
            raise ValueError('Unsupported PYTORCH_API schema in ' + str(path))
        fwd = 'a.fwdThreadId' if 'fwdThreadId' in columns else '0'
        query = '''SELECT a.rowid,n.value,d.value,s.value,''' + fwd + '''
        FROM PYTORCH_API a JOIN STRING_IDS n ON a.name=n.id
        LEFT JOIN STRING_IDS d ON a.inputDtypes=d.id
        LEFT JOIN STRING_IDS s ON a.inputShapes=s.id WHERE a.type=50001'''
        for rowid, name, dtypes, shapes, forward_tid in connection.execute(query):
            phase = 'backward' if ('backward' in name.lower() or name.endswith('_grad') or forward_tid) else 'forward_or_optimizer_or_host'
            yield name, dtypes or '', shapes or '', phase, {'path': source_path, 'table': 'PYTORCH_API', 'rowid': rowid}
    finally:
        connection.close()


def trace_events(path):
    source_path = str(path.resolve())
    with path.open(encoding='utf-8') as f:
        data = json.load(f)
    events = data.get('traceEvents', []) if isinstance(data, dict) else data
    for i, event in enumerate(events):
        if event.get('cat') not in {'cpu_op', 'operator'} or event.get('ph') != 'X':
            continue
        args = event.get('args', {})
        dtypes, shapes = args.get('Input Dtypes', ''), args.get('Input Shapes', '')
        if isinstance(dtypes, list):
            dtypes = ';'.join(str(x) for x in dtypes)
        if isinstance(shapes, list):
            shapes = ';'.join(','.join(str(d) for d in x) if isinstance(x, list) else str(x) for x in shapes)
        name = event.get('name', '')
        phase = 'backward' if ('backward' in name.lower() or args.get('Fwd thread id')) else 'forward_or_optimizer_or_host'
        yield name, dtypes, shapes, phase, {'path': source_path, 'event_index': i}


def write_csv(path, rows, fields):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            values = {k: json.dumps(row.get(k), ensure_ascii=False) if isinstance(row.get(k), (list, dict)) else row.get(k, '') for k in fields}
            # Spreadsheet imports must not evaluate source expressions as formulas.
            writer.writerow({k: "'" + str(v) if str(v).startswith(('=', '+', '-', '@', "'")) else v for k, v in values.items()})


def discover(code, profile, out):
    if not code.exists() or not profile.exists():
        raise ValueError('Code and profile paths must exist')
    if out.exists():
        raise ValueError('Output must be a new directory')
    calls, wrappers, source_files, source_errors = source_index(code)
    databases = [profile] if profile.is_file() and profile.suffix == '.db' else sorted(profile.rglob('ascend_pytorch_profiler_*.db'))
    traces = [] if databases else ([profile] if profile.is_file() and profile.suffix == '.json' else sorted(profile.rglob('trace_view.json')))
    if not databases and not traces:
        raise ValueError('No supported Ascend profiler database or trace_view.json')
    signatures, excluded, sources = {}, collections.Counter(), []
    for path in databases + traces:
        sources.append({'path': str(path.resolve()), 'sha256': digest(path), 'format': 'sqlite' if path in databases else 'trace'})
        for name, dtypes, shapes, phase, evidence in (db_events(path) if path in databases else trace_events(path)):
            namespace = name.split('::')[0]
            if not name.startswith(PREFIXES) and not ('::' in name and namespace in wrappers):
                excluded[name] += 1
                continue
            key = (name, dtypes, shapes)
            if key not in signatures:
                inputs = parse_inputs(dtypes, shapes)
                leaf = name.split('::')[-1].split('.')[0]
                missing = ['dispatcher_overload', 'input_devices', 'stride_and_alias', 'actual_model_values']
                missing += ['argument_' + str(i['position']) + '_' + i['kind'] for i in inputs if i['kind'] != 'tensor']
                if any(i.get('shape') is None for i in inputs if i['kind'] == 'tensor'):
                    missing.append('tensor_shape')
                can_construct = name.startswith('aten::') and leaf in UNARY and len(inputs) == 1 and inputs[0]['kind'] == 'tensor' and inputs[0]['shape'] is not None
                if not can_construct:
                    missing.append('call_attributes_and_schema')
                signatures[key] = {'case_id': 'TP-' + hashlib.sha256(json.dumps(key, separators=(',', ':')).encode()).hexdigest()[:16],
                    'operator': name, 'api_candidate': 'torch.ops.' + name.replace('::', '.'),
                    'classification': 'framework_dispatcher' if name.startswith(PREFIXES) else 'registered_torch_wrapper',
                    'raw_input_dtypes': dtypes, 'raw_input_shapes': shapes, 'inputs': inputs, 'attrs': {},
                    'source_kind': 'model_shape', 'readiness': 'MODEL_SHAPE_READY' if can_construct else 'NEEDS_BINDING',
                    'missing_parameters': missing, 'construction': {'values': 'generated_not_model_dump', 'layout': 'contiguous_assumption_not_observed'} if can_construct else None,
                    'source_candidates': calls.get(leaf, []), 'observed_calls': 0, 'phase_calls': {}, 'evidence': []}
            row = signatures[key]
            row['observed_calls'] += 1
            row['phase_calls'][phase] = row['phase_calls'].get(phase, 0) + 1
            if len(row['evidence']) < 3:
                row['evidence'].append(evidence)
    rows = sorted(signatures.values(), key=lambda x: (x['operator'], x['case_id']))
    grouped = collections.defaultdict(list)
    for row in rows:
        grouped[row['operator']].append(row)
    apis = [{'operator': name, 'signature_count': len(values), 'observed_calls': sum(v['observed_calls'] for v in values),
             'model_shape_ready': sum(v['readiness'] == 'MODEL_SHAPE_READY' for v in values),
             'source_candidate_count': len(values[0]['source_candidates'])} for name, values in sorted(grouped.items())]
    summary = {'operators': len(apis), 'signatures': len(rows), 'observed_calls': sum(r['observed_calls'] for r in rows),
        'readiness_counts': dict(collections.Counter(r['readiness'] for r in rows)), 'excluded_events': dict(excluded),
        'device_executions': 0, 'test_status': 'NOT_RUN', 'code_root': str(code.resolve()), 'profile_root': str(profile.resolve()),
        'source_files': source_files, 'profile_files': sources, 'source_parse_errors': source_errors,
        'limits': ['Static source candidates are not bound to the captured commit or dynamic call.',
                   'Forward, optimizer and host calls remain ambiguous without dynamic evidence.',
                   'Model-shape readiness permits constructed values and an explicit contiguous-layout assumption; not a restored model input.',
                   'Discovery is not numerical testing or standard 2.1 acceptance.']}
    out.mkdir(parents=True)
    (out / 'inventory.json').write_text(json.dumps({'summary': summary, 'apis': apis, 'signatures': rows}, ensure_ascii=False, indent=2) + '\n')
    (out / 'cases.json').write_text(json.dumps({'schema_version': 1, 'summary': {'device_executions': 0, 'test_status': 'NOT_RUN'}, 'cases': rows}, ensure_ascii=False, indent=2) + '\n')
    write_csv(out / 'inventory.csv', apis, ['operator', 'signature_count', 'observed_calls', 'model_shape_ready', 'source_candidate_count'])
    write_csv(out / 'readiness.csv', rows, ['case_id', 'operator', 'readiness', 'inputs', 'attrs', 'missing_parameters', 'observed_calls', 'phase_calls', 'source_candidates', 'evidence'])
    display_rows = []
    for row in rows:
        view = {key: row[key] for key in ('operator', 'case_id', 'inputs', 'observed_calls', 'phase_calls', 'readiness', 'missing_parameters')}
        view['source_candidates'] = [{key: source[key] for key in ('path', 'line', 'call')}
                                     for source in row['source_candidates'][:3]]
        view['source_candidate_count'] = len(row['source_candidates'])
        display_rows.append(view)
    safe_data = json.dumps(display_rows, ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Torch API 调用与测试准备</title>
<style>body{font:15px/1.6 system-ui;margin:28px;color:#16324f}input,select{padding:8px;margin:8px}table{border-collapse:collapse;width:100%}th,td{padding:9px;border:1px solid #ddd;vertical-align:top}th{background:#edf4f9}td{overflow-wrap:anywhere}.pending{background:#fff0db}</style>
<h1>Torch API 调用与测试准备</h1><p>设备执行 0；测试状态 NOT_RUN。下表为原始 profiling 观测与源码候选，不包含精度通过结论。</p><p>算子 OP_COUNT；输入签名 SIG_COUNT；观测调用 CALL_COUNT。</p>
<p><a href="inventory.csv">API CSV</a> · <a href="readiness.csv">逐签名 CSV</a> · <a href="cases.json">用例输入</a> · <a href="inventory.json">来源与完整记录</a></p>
<input id="q" placeholder="API、shape、dtype 或源码"><select id="state"><option value="">全部</option><option>MODEL_SHAPE_READY</option><option>NEEDS_BINDING</option></select><p id="count"></p><table><thead><tr><th>API / ID</th><th>Shape / dtype</th><th>调用 / 阶段</th><th>准备状态 / 缺项</th><th>源码候选</th></tr></thead><tbody id="rows"></tbody></table>
<script>const data=DATA;const esc=v=>String(v).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));function render(){let q=document.getElementById('q').value.toLowerCase(),s=document.getElementById('state').value;let rows=data.filter(r=>(!s||r.readiness===s)&&JSON.stringify(r).toLowerCase().includes(q));document.getElementById('count').textContent=rows.length+' / '+data.length+' 条签名；每页显示前 200 条，CSV 保留全量';document.getElementById('rows').innerHTML=rows.slice(0,200).map(r=>'<tr><td>'+esc(r.operator)+'<br>'+esc(r.case_id)+'</td><td>'+esc(JSON.stringify(r.inputs))+'</td><td>'+r.observed_calls+'<br>'+esc(JSON.stringify(r.phase_calls))+'</td><td class="pending">'+esc(r.readiness)+'<br>'+esc(r.missing_parameters.join(', '))+'</td><td>'+esc(JSON.stringify(r.source_candidates))+'</td></tr>').join('');}document.getElementById('q').addEventListener('input',render);document.getElementById('state').addEventListener('change',render);render();</script></html>'''
    page = page.replace('OP_COUNT', str(len(apis))).replace('SIG_COUNT', str(len(rows))).replace('CALL_COUNT', str(summary['observed_calls'])).replace('DATA', safe_data)
    (out / 'report.html').write_text(page)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--code', required=True, type=Path)
    parser.add_argument('--profile', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    try:
        result = discover(args.code, args.profile, args.out)
    except (ValueError, OSError, sqlite3.Error) as error:
        parser.exit(2, str(error) + '\n')
    print(json.dumps({k: result[k] for k in ['operators', 'signatures', 'observed_calls', 'readiness_counts', 'device_executions']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
