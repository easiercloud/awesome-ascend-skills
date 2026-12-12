"""Discovery invariants using a small profiler schema, no devices or torch."""
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'skills/ops/torch-op-validation/scripts/discover_project.py'
spec = importlib.util.spec_from_file_location('discovery', SCRIPT)
discovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(discovery)


class DiscoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.code = self.root / 'code'
        self.code.mkdir()
        (self.code / 'model.py').write_text('import torch as t\nimport torch.nn.functional as F\nx=t.rsqrt(y)\nz=F.rms_norm(x, (8,), eps=1e-6)\n')
        self.profile = self.root / 'profile'
        self.profile.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def database(self, name, events):
        p = self.profile / name
        con = sqlite3.connect(p)
        con.executescript('CREATE TABLE STRING_IDS(id INTEGER,value TEXT);CREATE TABLE PYTORCH_API(name INTEGER,inputDtypes INTEGER,inputShapes INTEGER,type INTEGER,fwdThreadId INTEGER);')
        idx = 1
        for operator, dtype, shape, event_type in events:
            for i, value in enumerate([operator, dtype, shape]):
                con.execute('INSERT INTO STRING_IDS VALUES(?,?)', (idx+i, value))
            con.execute('INSERT INTO PYTORCH_API VALUES(?,?,?,?,?)', (idx,idx+1,idx+2,event_type,0))
            idx += 3
        con.commit(); con.close()

    def test_dedup_source_candidates_and_missing_attributes(self):
        events = [('aten::rsqrt','float','2,8',50001), ('aten::view','float; ScalarList','2,8;',50001), ('aclnnRmsNorm','float','2,8',50001), ('triton::kernel','float','2,8',50001), ('aten::rsqrt','float','2,8',50002)]
        self.database('ascend_pytorch_profiler_0.db',events)
        self.database('ascend_pytorch_profiler_1.db',events)
        out = self.root/'out';s=discovery.discover(self.code,self.profile,out)
        self.assertEqual((s['operators'],s['signatures'],s['observed_calls']),(2,2,4))
        rows=json.loads((out/'cases.json').read_text())['cases']
        rsqrt=next(r for r in rows if r['operator']=='aten::rsqrt')
        self.assertEqual(rsqrt['inputs'][0]['shape'],[2,8])
        self.assertEqual(rsqrt['source_candidates'][0]['line'],3)
        self.assertEqual(rsqrt['source_candidates'][0]['call'],'torch.rsqrt')
        self.assertEqual(rsqrt['readiness'],'MODEL_SHAPE_READY')
        view=next(r for r in rows if r['operator']=='aten::view')
        self.assertEqual(view['readiness'],'NEEDS_BINDING')
        self.assertIn('argument_1_ScalarList',view['missing_parameters'])
        self.assertEqual(view['attrs'],{})
        self.assertEqual(s['device_executions'],0)

    def test_custom_namespace_requires_torch_registration(self):
        (self.code/'registration.py').write_text('import torch\nlib=torch.library.Library("myops", "DEF")\n')
        self.database('ascend_pytorch_profiler_0.db',[('myops::foo','float','4',50001),('unproven::foo','float','4',50001)])
        out=self.root/'out';s=discovery.discover(self.code,self.profile,out)
        self.assertEqual(s['operators'],1)
        row=json.loads((out/'cases.json').read_text())['cases'][0]
        self.assertEqual(row['classification'],'registered_torch_wrapper')
        self.assertEqual(row['readiness'],'NEEDS_BINDING')

    def test_trace_fallback_and_html_escaping(self):
        (self.profile/'trace_view.json').write_text(json.dumps({'traceEvents':[{'cat':'cpu_op','ph':'X','name':'aten::rsqrt','args':{'Input Dtypes':['float'],'Input Shapes':[[2,8]]}}, {'cat':'kernel','ph':'X','name':'aten::fake'}]}))
        s=discovery.discover(self.code,self.profile,self.root/'out')
        self.assertEqual(s['signatures'],1)
        self.assertIn('NOT_RUN',(self.root/'out/report.html').read_text())

    def test_unknown_shape_is_not_scalar_or_ready(self):
        self.assertIsNone(discovery.parse_inputs('float','unknown')[0]['shape'])
        self.assertEqual(discovery.parse_inputs('float','')[0]['shape'],[])
        self.database('ascend_pytorch_profiler_0.db',[('aten::rsqrt','float','unknown',50001)])
        out=self.root/'out';discovery.discover(self.code,self.profile,out)
        self.assertEqual(json.loads((out/'cases.json').read_text())['cases'][0]['readiness'],'NEEDS_BINDING')


if __name__=='__main__':
    unittest.main()
