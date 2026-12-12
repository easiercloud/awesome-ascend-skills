#!/usr/bin/env python3
"""Join three frozen-call execution records, assess leaves and render a report."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from precision_engine import compare


def build(paths, level, out):
    records = {role: json.loads(path.read_text()) for role, path in paths.items()}
    for role, row in records.items():
        if row.get('status') != 'COMPLETED' or row.get('role') != role:
            raise ValueError('Expected a completed execution for role ' + role)
        tensor_file = paths[role].parent / 'outputs.pt'
        if hashlib.sha256(tensor_file.read_bytes()).hexdigest() != row.get('output_sha256'):
            raise ValueError('Output evidence hash mismatch: ' + role)
    identity = [(r['case_id'], r['fixture_sha256']) for r in records.values()]
    if len(set(identity)) != 1:
        raise ValueError('Executions do not share the same frozen case and inputs')
    leaves = {role: {x['output_name']: x for x in r['outputs']} for role, r in records.items()}
    if any(len(leaves[role]) != len(records[role]['outputs']) for role in records):
        raise ValueError('Duplicate output leaf')
    if any(set(x) != set(leaves['candidate']) for x in leaves.values()):
        raise ValueError('Output/gradient leaf structures differ')
    comparisons, results = [], []
    for name, candidate in leaves['candidate'].items():
        group = {role: values[name] for role, values in leaves.items()}
        if any(x['shape'] != candidate['shape'] for x in group.values()):
            raise ValueError('Output shape mismatch')
        assessment = compare(dict(dtype=candidate['dtype'], shape=candidate['shape'], level=level,
            role_dtypes={role:x['dtype'] for role,x in group.items()},
            **{role:x['values'] for role,x in group.items()}))
        phase = 'backward' if name.startswith('input_grad.') else 'forward'
        comparisons.append(dict(case_id=identity[0][0], operator=records['candidate']['operator'],
            phase=phase, api_type='floating', api_family='unclassified', api_layer='torch',
            output_name=name, shape=candidate['shape'], dtype=candidate['dtype'],
            candidate_name=records['candidate']['device'], peer_name=records['peer']['device'],
            golden_name=records['golden']['device'],
            **{k:v for k,v in assessment.items() if k != 'normal_metrics'}))
        results.append(dict(case_id=identity[0][0] + ':' + name, operator=records['candidate']['operator'],
            phase=phase, suite='accuracy', backend=records['candidate']['device'], reference=records['peer']['device'],
            status=assessment['standard21']['numerical_status'], detail='Floating initial assessment; formal acceptance BLOCKED; ATK NOT_RUN.',
            metrics=[], evidence=['evidence/'+role+'.json' for role in records],
            metadata={'output_name':name, 'formal_status':'BLOCKED', 'execution_engine':'torch', 'atk_status':'NOT_RUN'}))
    out.mkdir(parents=True)
    (out/'evidence').mkdir()
    for role,path in paths.items():
        shutil.copyfile(path,out/'evidence'/(role+'.json'))
    bundle=dict(schema_version='1.0', run=dict(id=identity[0][0], standard_id='ascend-operator-precision-2.1',
        evidence_class='hardware', metadata={'purpose':'Initial floating assessment of framework execution; formal coverage not evaluated.'}),
        results=results, precision_comparisons=comparisons)
    (out/'bundle.json').write_text(json.dumps(bundle,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    return out/'bundle.json'


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for role in ['candidate','peer','golden']:parser.add_argument('--'+role,type=Path,required=True)
    parser.add_argument('--level',choices=['L0','L1','L2'],required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    try: build({role:getattr(args,role) for role in ['candidate','peer','golden']},args.level,args.out)
    except (ValueError,KeyError,OSError,TypeError) as error:parser.exit(2,str(error)+'\n')
    import subprocess,sys
    return subprocess.call([sys.executable,str(Path(__file__).with_name('render_report.py')),str(args.out/'bundle.json'),'--out',str(args.out/'report')])


if __name__=='__main__':raise SystemExit(main())
