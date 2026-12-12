import importlib.util
from pathlib import Path
import unittest

PATH=Path(__file__).resolve().parents[1]/'skills/ops/torch-op-validation/scripts/report_inventory.py'
spec=importlib.util.spec_from_file_location('inventory_report',PATH)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


class InventoryReportTest(unittest.TestCase):
    def test_discovery_cannot_turn_into_test_pass(self):
        source={'summary':{'device_executions':0},'apis':[{'operator':'aten::sigmoid','signature_count':4,'observed_calls':12,'model_shape_ready':2}]}
        result=module.bundle(source)
        self.assertEqual(len(result['results']),5)
        self.assertEqual({x['status'] for x in result['results']},{'NOT_RUN'})
        self.assertEqual(result['run']['metadata']['device_executions'],0)
        self.assertEqual({x['suite'] for x in result['results']},{'function','accuracy','memory','performance','determinism'})
