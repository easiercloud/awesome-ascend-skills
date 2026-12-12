"""Validate explicit case binding and resource gating without installing Torch."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / 'skills/ops/torch-op-validation/scripts/torch_case_runner.py'
SPEC = importlib.util.spec_from_file_location('torch_case_runner', SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class CaseRunnerTest(unittest.TestCase):
    def case(self):
        return {'cases': [{'case_id': 'one', 'operator': 'torch.sigmoid', 'phase': 'forward',
            'attrs': {}, 'inputs': [{'name': 'input', 'shape': [4, 8], 'dtype': 'bfloat16',
                'generator': {'distribution': 'normal', 'seed': 8}}]}]}

    def test_validate_needs_no_torch(self):
        self.assertEqual(len(runner.validate(self.case(), 128)), 1)

    def test_dispatcher_path_and_binding_gate(self):
        data = self.case();data['cases'][0]['operator'] = 'aten::sigmoid'
        self.assertEqual(len(runner.validate(data, 128)), 1)
        data['cases'][0]['readiness'] = 'NEEDS_BINDING'
        with self.assertRaisesRegex(ValueError, 'NEEDS_BINDING'):
            runner.validate(data, 128)

    def test_large_shape_is_rejected_without_reduction(self):
        data = self.case();data['cases'][0]['inputs'][0]['shape'] = [65536, 65536]
        with self.assertRaisesRegex(ValueError, 'max-bytes'):
            runner.validate(data, 128)
        self.assertEqual(data['cases'][0]['inputs'][0]['shape'], [65536, 65536])

    def test_unresolved_parameters_do_not_execute(self):
        data = self.case();data['cases'][0]['missing_parameters'] = ['dim']
        with self.assertRaisesRegex(ValueError, 'missing_parameters'):
            runner.validate(data, 128)

    def test_backward_needs_frozen_upstream(self):
        data = self.case();data['cases'][0]['phase'] = 'forward_backward'
        with self.assertRaisesRegex(ValueError, 'upstream'):
            runner.validate(data, 128)

    def test_duplicate_identity_or_keyword_rejected(self):
        data = self.case();data['cases'].append(copy.deepcopy(data['cases'][0]))
        with self.assertRaisesRegex(ValueError, 'unique'):
            runner.validate(data, 1024)
        data = self.case();data['cases'][0]['inputs'][0]['binding'] = 'keyword';data['cases'][0]['attrs']['input'] = 3
        with self.assertRaisesRegex(ValueError, 'collision'):
            runner.validate(data, 1024)

    def test_gpu_requires_preflight(self):
        with self.assertRaisesRegex(ValueError, 'preflight'):
            runner.preflight('npu:0', None)
        self.assertFalse(runner.preflight('cpu', None)['required'])

    def test_failed_preflight_halts_before_torch_import(self):
        with mock.patch.object(runner, 'load_torch') as load:
            with self.assertRaisesRegex(ValueError, 'preflight failed'):
                runner.execute(Path('absent.json'), 'one', 'candidate', 'cuda:0', Path('absent-out'),
                    [sys.executable, '-c', 'raise SystemExit(9)'], 128)
            load.assert_not_called()

    def test_validate_cli_with_no_device(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'cases.json';p.write_text(json.dumps(self.case()))
            done = subprocess.run([sys.executable, str(SCRIPT), 'validate', str(p)], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(json.loads(done.stdout)['operator_calls'], 0)


if __name__ == '__main__':
    unittest.main()
