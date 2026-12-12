import importlib.util
import json
import hashlib
from pathlib import Path
import sys
import tempfile
import subprocess
import unittest

SCRIPTS=Path(__file__).resolve().parents[1]/'skills/ops/torch-op-validation/scripts'
sys.path.insert(0,str(SCRIPTS))
import assess_executions as subject


class AssessmentTest(unittest.TestCase):
    def fixtures(self,root):
        paths={}
        for role in ['candidate','peer','golden']:
            p=root/role;p.mkdir();(p/'outputs.pt').write_bytes(b'unit-test-output')
            record=dict(status='COMPLETED',role=role,device='cpu',operator='aten::sigmoid',case_id='unit-case',
                fixture_sha256='frozen-input',output_sha256=hashlib.sha256(b'unit-test-output').hexdigest(),
                outputs=[dict(output_name='output',dtype='float32',shape=[2],values=[.5,.75])])
            path=p/'execution.json';path.write_text(json.dumps(record));paths[role]=path
        return paths

    def test_three_role_join_and_initial_verdict(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);paths=self.fixtures(root)
            result=json.loads(subject.build(paths,'L1',root/'result').read_text())
            self.assertEqual(result['precision_comparisons'][0]['standard21']['numerical_status'],'PASS')
            self.assertEqual(result['precision_comparisons'][0]['standard21']['formal_status'],'BLOCKED')

    def test_different_frozen_input_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);paths=self.fixtures(root);p=paths['peer'];x=json.loads(p.read_text());x['fixture_sha256']='other';p.write_text(json.dumps(x))
            with self.assertRaisesRegex(ValueError,'frozen'):subject.build(paths,'L1',root/'result')

    def test_tampered_output_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);paths=self.fixtures(root);(paths['golden'].parent/'outputs.pt').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'hash'):subject.build(paths,'L1',root/'result')

    def test_cli_generates_report(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);paths=self.fixtures(root)
            command=[sys.executable,str(SCRIPTS/'assess_executions.py'),'--level','L1','--out',str(root/'delivery')]
            for role,path in paths.items():command.extend(['--'+role,str(path)])
            result=subprocess.run(command,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertTrue((root/'delivery/report/precision_comparison.csv').exists())
