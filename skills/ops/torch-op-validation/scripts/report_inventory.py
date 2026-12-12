#!/usr/bin/env python3
"""Render a discovery inventory as a five-suite NOT_RUN report; no device calls."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


def bundle(inventory):
    rows=[]
    for api in inventory['apis']:
        identity='api-'+hashlib.sha256(api['operator'].encode()).hexdigest()[:16]
        for suite in ['function','accuracy','memory','performance','determinism']:
            rows.append(dict(case_id=identity,operator=api['operator'],phase='observed_dispatcher',
                suite=suite,backend='pending',reference='',status='NOT_RUN',
                detail='Profiling observation only; no operator test executed.',metrics=[],
                evidence=['inventory.json'],metadata={'signature_count':api['signature_count'],
                    'observed_calls':api['observed_calls'],'source_kind':'model_shape',
                    'readiness_model_shape_count':api['model_shape_ready'],'formal_status':'NOT_EVALUATED'}))
    return dict(schema_version='1.0',run=dict(id='project-discovery',standard_id='ascend-operator-precision-2.1',
        evidence_class='unverified',metadata={'device_executions':0,'discovery_summary':inventory['summary']}),results=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inventory',type=Path);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.out.exists():parser.error('Output must be a new directory')
    data=json.loads(args.inventory.read_text());result=bundle(data)
    args.out.mkdir(parents=True)
    shutil.copyfile(args.inventory,args.out/'inventory.json')
    source=args.out/'bundle.json';source.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return subprocess.call([sys.executable,str(Path(__file__).with_name('render_report.py')),str(source),'--out',str(args.out/'report')])


if __name__=='__main__':raise SystemExit(main())
