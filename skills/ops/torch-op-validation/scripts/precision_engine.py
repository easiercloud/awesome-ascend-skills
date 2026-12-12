#!/usr/bin/env python3
"""Compute per-leaf floating standard-2.1 initial results from decoded outputs.

This module performs no device calls. JSON records are supplied by an execution
adapter; input/compute dtype, coverage and formal acceptance are verified outside
this numerical component. NaN/Inf use string tokens in portable JSON.
"""
import argparse
import json
import math
from pathlib import Path
import struct

LEVELS = {'L0': (10.0, 2.0, 2.0), 'L1': (5.0, 1.5, 1.5), 'L2': (2.0, 1.2, 1.2)}
THRESHOLDS = {'float16': (2**-11, 2**-16), 'bfloat16': (2**-8, 2**-16),
              'float32': (2**-14, 2**-30)}
GOLDEN = {'float16': 'float32', 'bfloat16': 'float32', 'float32': 'float32'}
PAIRS = {'candidate_golden': ('candidate', 'golden'),
         'peer_golden': ('peer', 'golden'), 'candidate_peer': ('candidate', 'peer')}


def flatten(values):
    if isinstance(values, list):
        out = []
        for value in values:
            out.extend(flatten(value))
        return out
    if isinstance(values, str):
        tokens = {'nan': math.nan, 'inf': math.inf, '+inf': math.inf, '-inf': -math.inf}
        if values.lower() not in tokens:
            raise ValueError('Unknown numeric token: ' + values)
        return [tokens[values.lower()]]
    if type(values) not in (int, float) or not math.isfinite(values):
        raise ValueError('Values must be finite real numbers or explicit NaN/Inf tokens')
    return [float(values)]


def same_special(a, b):
    return (math.isnan(a) and math.isnan(b)) or a == b


def metrics(actual, golden, indices):
    if not indices:
        return {'mare': None, 'mere': None, 'rmse': None}
    ae = [abs(actual[i] - golden[i]) for i in indices]
    re = [e / (abs(golden[i]) + 1e-7) for i, e in zip(indices, ae)]
    # hypot avoids intermediate square overflow for otherwise finite errors.
    return {'mare': max(re), 'mere': math.fsum(e / len(re) for e in re),
            'rmse': math.hypot(*ae) / math.sqrt(len(ae))}


def diagnostics(a, b):
    finite = [i for i, (x, y) in enumerate(zip(a, b)) if math.isfinite(x) and math.isfinite(y)]
    ae = [abs(a[i] - b[i]) for i in finite]
    m = metrics(a, b, finite)
    return {'bitwise_equal': None, 'bitwise_mismatch_count': None, 'max_ulp': None,
            'max_abs': max(ae) if ae else None,
            'mean_abs': math.fsum(e / len(ae) for e in ae) if ae else None,
            'max_rel': m['mare'], 'mean_rel': m['mere'], 'rmse': m['rmse'],
            'excluded_count': len(a) - len(finite)}


def _encoded(value, dtype):
    if dtype == 'float16':
        return int.from_bytes(struct.pack('>e', value), 'big'), 16
    u = int.from_bytes(struct.pack('>f', value), 'big')
    if dtype == 'bfloat16':
        u = ((u + 0x7fff + ((u >> 16) & 1)) >> 16) & 0xffff
        return u, 16
    return u, 32


def _ulp(a, b, dtype):
    distances = []
    for x, y in zip(a, b):
        if not math.isfinite(x) or not math.isfinite(y):
            continue
        try:
            u, width = _encoded(x, dtype); v, _ = _encoded(y, dtype)
        except (OverflowError, struct.error):
            return None
        s = 1 << (width - 1)
        # Infinity after diagnostic narrowing is not assigned a finite ULP.
        exponent_mask = 0x7c00 if dtype == 'float16' else (0x7f80 if dtype == 'bfloat16' else 0x7f800000)
        if (u & exponent_mask) == exponent_mask or (v & exponent_mask) == exponent_mask:
            return None
        distances.append(abs((s-u if u & s else u) - (s-v if v & s else v)))
    return max(distances) if distances else None


def compare(record):
    """Return initial floating verdict and report-compatible per-leaf fields.

    Required: candidate, peer, golden arrays; dtype and level. Optional shape,
    role_dtypes, raw_bits (hex strings per role), chip_generation and inf_nan_mode.
    No supplied PASS/FAIL metadata is used as a numerical input.
    """
    dtype = record['dtype']; level = record['level']
    if dtype not in THRESHOLDS or level not in LEVELS:
        raise ValueError('Supported real floating dtypes: float16/bfloat16/float32; levels: L0/L1/L2')
    arrays = {k: flatten(record[k]) for k in ('candidate', 'peer', 'golden')}
    n = len(arrays['golden'])
    if any(len(v) != n for v in arrays.values()):
        raise ValueError('Three output arrays must have equal lengths')
    shape = record.get('shape', [n])
    if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
        raise ValueError('shape must contain nonnegative integer dimensions')
    if math.prod(shape) != n:
        raise ValueError('Shape element count does not match flattened output length')
    dtypes = record.get('role_dtypes', {'candidate': dtype, 'peer': dtype, 'golden': GOLDEN[dtype]})
    if dtypes != {'candidate': dtype, 'peer': dtype, 'golden': GOLDEN[dtype]}:
        raise ValueError('Role output dtypes differ from this floating comparison scheme')
    a, p, g = (arrays[k] for k in ('candidate', 'peer', 'golden'))
    threshold, error = THRESHOLDS[dtype]
    finite = [i for i in range(n) if all(math.isfinite(x[i]) for x in (a, p, g))]
    normal = [i for i in finite if abs(g[i]) >= threshold]
    small = [i for i in finite if abs(g[i]) < threshold]
    ma, mp = metrics(a, g, normal), metrics(p, g, normal)
    ratios = {key: ma[key] / max(mp[key], threshold) if normal else None for key in ma}
    ca = sum(abs(a[i]-g[i]) > error for i in small) if small else None
    cp = sum(abs(p[i]-g[i]) > error for i in small) if small else None
    small_ratio = ca / max(cp, 1) if small else None
    finite_set = set(finite)
    nonfinite = [i for i in range(n) if i not in finite_set]
    nf_status = 'NOT_APPLICABLE'; issues = {}; nf_unresolved=[]; nf_failed=[]
    if nonfinite:
        if record.get('chip_generation') != '910b_or_later' or record.get('inf_nan_mode') != 1:
            nf_status = 'BLOCKED'; nf_unresolved = nonfinite
        else:
            for i in nonfinite:
                if same_special(a[i], p[i]) or (not math.isfinite(g[i]) and same_special(a[i], g[i])):
                    continue
                if same_special(p[i], g[i]): nf_failed.append(i)
                else: nf_unresolved.append(i)
            nf_status = 'FAIL' if nf_failed else ('BLOCKED' if nf_unresolved else 'PASS')
    for key, limit in zip(('mare','mere','rmse'), LEVELS[level]):
        if ratios[key] is not None and ratios[key] > limit:
            issues[key+'_ratio'] = f'{key.upper()} ratio {ratios[key]:.12g} exceeds {level} limit {limit}'
    if small_ratio is not None and small_ratio > 2:
        issues['small_value_ratio'] = 'Small-value error-count ratio exceeds 2'
    if nf_status in ('FAIL', 'BLOCKED'):
        issues['nonfinite_status'] = 'Nonfinite positions fail or require platform/formula verification'
    failed = any(k != 'nonfinite_status' for k in issues) or nf_status == 'FAIL'
    numerical = 'FAIL' if failed else ('BLOCKED' if not n or nf_status == 'BLOCKED' else 'PASS')
    standard = {'level': level, 'numerical_status': numerical, 'formal_status': 'BLOCKED',
        'detail': 'Computed initial numerical result; formal coverage/execution/recheck require separate evidence.',
        'mare_ratio': ratios['mare'], 'mere_ratio': ratios['mere'], 'rmse_ratio': ratios['rmse'],
        'ratio_denominator_err': threshold, 'small_value_threshold': threshold, 'small_value_error': error,
        'candidate_error_count': ca, 'peer_error_count': cp, 'small_value_ratio': small_ratio,
        'nonfinite_status': nf_status, 'recheck_status': 'NOT_RUN', 'issue_fields': issues}
    diags = {name: diagnostics(arrays[left], arrays[right]) for name,(left,right) in PAIRS.items()}
    bits = record.get('raw_bits', {})
    for name,(left,right) in PAIRS.items():
        diags[name]['max_ulp'] = _ulp(arrays[left], arrays[right], dtype)
        if dtypes[left] == dtypes[right] and left in bits and right in bits:
            width = 32 if dtypes[left] == 'float32' else 16
            decoded=[]
            for role in (left,right):
                if len(bits[role]) != n: raise ValueError('raw_bits length mismatch')
                values=[int(s,16) for s in bits[role]]
                if any(v < 0 or v >= 1 << width for v in values):raise ValueError('raw_bits width mismatch')
                decoded.append(values)
            mismatch=sum(x != y for x,y in zip(*decoded))
            diags[name].update(bitwise_equal=mismatch==0,bitwise_mismatch_count=mismatch)
    result={'standard21':standard,'diagnostics':diags,
        'context':{'normal_domain_elements':len(normal),'small_value_domain_elements':len(small),
                   'nonfinite_positions':nonfinite,'nonfinite_failed_positions':nf_failed,
                   'nonfinite_unresolved_positions':nf_unresolved,'elements':n},
        'normal_metrics':{'candidate':ma,'peer':mp},
        'diagnostic_definition':{'statistics_dtype':'Python binary64, decoded real values',
            'relative_error':'abs(a-b)/(abs(b)+1e-7)',
            'ulp':f'Finite values rounded to {dtype} for diagnostics; BF16 round-to-nearest-even',
            'binary':'Original raw_bits required; not reconstructed from decoded JSON values',
            'golden':'Comparison does not verify how Golden was computed; adapter must retain dtype/execution evidence'}}
    # Overflow cannot silently produce a JSON Infinity or numerical PASS.
    try: json.dumps(result, allow_nan=False)
    except ValueError as exc: raise ValueError('Numeric overflow: rescale the measurement implementation, not the test input') from exc
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    try:
        result=compare(json.loads(args.input.read_text()))
        with args.out.open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    except (ValueError,KeyError,TypeError,OSError) as exc:
        parser.exit(2,str(exc)+'\n')
    return 1 if result['standard21']['numerical_status'] != 'PASS' else 0

if __name__=='__main__':raise SystemExit(main())
