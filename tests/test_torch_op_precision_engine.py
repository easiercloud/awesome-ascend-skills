"""Numerical boundary tests independent of report fixtures and device adapters."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPTS=Path(__file__).resolve().parents[1]/'skills/ops/torch-op-validation/scripts'
spec=importlib.util.spec_from_file_location('precision_engine',SCRIPTS/'precision_engine.py')
engine=importlib.util.module_from_spec(spec);spec.loader.exec_module(engine)
spec2=importlib.util.spec_from_file_location('precision_comparison',SCRIPTS/'precision_comparison.py')
report=importlib.util.module_from_spec(spec2);spec2.loader.exec_module(report)


class PrecisionEngineTest(unittest.TestCase):
    def case(self,**changes):
        record=dict(dtype='float32',level='L1',shape=[2],candidate=[1,2],peer=[1,2],golden=[1,2])
        record.update(changes);return record

    def test_identical_results_and_empty_small_domain(self):
        r=engine.compare(self.case());s=r['standard21']
        self.assertEqual(s['numerical_status'],'PASS');self.assertEqual(s['formal_status'],'BLOCKED')
        self.assertEqual(s['mare_ratio'],0);self.assertIsNone(s['small_value_ratio'])
        self.assertIsNone(s['candidate_error_count']);self.assertEqual(r['context']['small_value_domain_elements'],0)

    def test_ratio_floor_and_exact_boundary(self):
        # Golden 1 makes relative errors proportional to absolute errors. Use
        # RMSE ratio as an exact <= boundary while peer denominator exceeds err.
        r=engine.compare(self.case(shape=[1],candidate=[1.375],peer=[1.25],golden=[1]))
        self.assertEqual(r['standard21']['rmse_ratio'],1.5)
        self.assertEqual(r['standard21']['numerical_status'],'PASS')
        r=engine.compare(self.case(shape=[1],candidate=[1.3751],peer=[1.25],golden=[1]))
        self.assertEqual(r['standard21']['numerical_status'],'FAIL')
        self.assertIn('rmse_ratio',r['standard21']['issue_fields'])

    def test_zero_peer_error_uses_dtype_floor(self):
        r=engine.compare(self.case(shape=[1],candidate=[1+2**-14],peer=[1],golden=[1]))
        self.assertEqual(r['standard21']['ratio_denominator_err'],2**-14)
        self.assertEqual(r['standard21']['rmse_ratio'],1)

    def test_small_value_strict_error_and_ratio(self):
        # Error exactly at the limit is not counted. No normal-domain metrics.
        e=2**-30
        r=engine.compare(self.case(shape=[3],candidate=[e,e,e],peer=[0,0,0],golden=[0,0,0]))
        self.assertEqual(r['standard21']['candidate_error_count'],0)
        self.assertIsNone(r['standard21']['mare_ratio'])
        r=engine.compare(self.case(shape=[3],candidate=[2*e]*3,peer=[0]*3,golden=[0]*3))
        self.assertEqual(r['standard21']['small_value_ratio'],3)
        self.assertEqual(r['standard21']['numerical_status'],'FAIL')
        r=engine.compare(self.case(shape=[2],candidate=[2*e]*2,peer=[0]*2,golden=[0]*2))
        self.assertEqual(r['standard21']['numerical_status'],'PASS')

    def test_threshold_equality_belongs_to_normal_domain(self):
        r=engine.compare(self.case(shape=[1],candidate=[2**-14],peer=[2**-14],golden=[2**-14]))
        self.assertEqual(r['context']['normal_domain_elements'],1)
        self.assertEqual(r['context']['small_value_domain_elements'],0)

    def test_nonfinite_platform_required_and_formula_unknown(self):
        c=self.case(shape=[1],candidate=['inf'],peer=['inf'],golden=['inf'])
        self.assertEqual(engine.compare(c)['standard21']['numerical_status'],'BLOCKED')
        c.update(chip_generation='910b_or_later',inf_nan_mode=1)
        self.assertEqual(engine.compare(c)['standard21']['numerical_status'],'PASS')
        c.update(candidate=['-inf'])
        self.assertEqual(engine.compare(c)['standard21']['numerical_status'],'FAIL')
        c.update(peer=['nan'])
        self.assertEqual(engine.compare(c)['standard21']['numerical_status'],'BLOCKED')

    def test_shape_dtype_and_nan_schema_rejected(self):
        for changes in [dict(shape=[3]),dict(dtype='complex64'),dict(candidate=[True,2]),dict(candidate=[math.nan,2]),
                        dict(role_dtypes=dict(candidate='float32',peer='float32',golden='float64'))]:
            with self.subTest(changes=changes),self.assertRaises(ValueError):engine.compare(self.case(**changes))

    def test_empty_output_does_not_become_numerical_pass(self):
        r=engine.compare(self.case(shape=[0],candidate=[],peer=[],golden=[]))
        self.assertEqual(r['standard21']['numerical_status'],'BLOCKED')
        self.assertIsNone(r['diagnostics']['candidate_peer']['max_abs'])

    def test_signed_zero_binary_and_ulp_are_distinct(self):
        r=engine.compare(self.case(candidate=[0.0,2],peer=[-0.0,2],golden=[0,2],
             raw_bits=dict(candidate=['00000000','40000000'],peer=['80000000','40000000'])))
        self.assertEqual(r['diagnostics']['candidate_peer']['bitwise_mismatch_count'],1)
        self.assertEqual(r['diagnostics']['candidate_peer']['max_ulp'],0)
        self.assertIsNone(r['diagnostics']['candidate_golden']['bitwise_equal'])

    def test_report_rejects_contradictory_initial_pass(self):
        sample=json.loads((SCRIPTS.parent/'assets/report-example.json').read_text())['precision_comparisons']
        for field,value in [('mare_ratio',6),('mere_ratio',1.6),('rmse_ratio',1.6),('small_value_ratio',3)]:
            rows=copy.deepcopy(sample);s=rows[0]['standard21'];s['numerical_status']='PASS';s['issue_fields']={}
            s.update(mare_ratio=1,mere_ratio=1,rmse_ratio=1,small_value_ratio=None)
            if field=='small_value_ratio':rows[0]['context']['small_value_domain_elements']=1
            s[field]=value
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,'contradicts'):report.validate_rows(rows)

    def test_cli_computes_not_supplied_verdict(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);f=p/'input.json';f.write_text(json.dumps(self.case(numerical_status='FAIL')))
            r=subprocess.run([sys.executable,str(SCRIPTS/'precision_engine.py'),str(f),'--out',str(p/'out.json')],capture_output=True,text=True)
            self.assertEqual(r.returncode,0,r.stderr)
            self.assertEqual(json.loads((p/'out.json').read_text())['standard21']['numerical_status'],'PASS')


if __name__=='__main__':unittest.main()
