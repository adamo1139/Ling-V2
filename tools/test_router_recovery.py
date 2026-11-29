"""Small CPU fixtures for safe router recovery and integrity screening."""
import io
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from repair_hf_router_from_dcp import repair
from check_router_weights import inspect


class RecoveryTests(unittest.TestCase):
    def fixture(self, root):
        src, dcp, out = root/'hf', root/'dcp', root/'fixed'
        src.mkdir(); dcp.mkdir()
        hfkey = 'model.layers.6.mlp.gate.weight'
        key = 'decoder.layers.6.mlp.router.weight'
        masterkey = 'chained_0.optimizer.state.fp32_param.' + key
        broken = torch.zeros(4, 8, dtype=torch.bfloat16)
        master = torch.linspace(-0.1, 0.2, 32).reshape(4, 8)
        other = torch.arange(16, dtype=torch.bfloat16).reshape(4, 4)
        save_file({hfkey: broken, 'other.weight': other}, src/'model.safetensors')
        (src/'config.json').write_text('{}')
        storage, specs = {}, {}
        for i, (name, t) in enumerate(((key, broken), (masterkey, master))):
            buffer = io.BytesIO(); torch.save(t, buffer)
            payload = buffer.getvalue(); (dcp/f'{i}.distcp').write_bytes(payload)
            # A tiny hashable index with the same fqn interface as DCP metadata.
            idx = type('Index', (), {'fqn': name})()
            storage[idx] = NS(relative_path=f'{i}.distcp', offset=0, length=len(payload))
            specs[name] = NS(size=t.shape, properties=NS(dtype=t.dtype),
                             chunks=[NS(offsets=[0,0], sizes=t.shape)])
        metadata = NS(storage_data=storage, state_dict_metadata=specs)
        return src, dcp, out, hfkey, master, other, metadata

    def test_recovery_preserves_unrelated_weights_and_source(self):
        with tempfile.TemporaryDirectory() as d:
            src, dcp, out, key, master, other, metadata = self.fixture(Path(d))
            self.assertEqual(inspect(src)['suspicious_tensors'], 1)
            with patch('repair_hf_router_from_dcp.FileSystemReader') as reader:
                reader.return_value.read_metadata.return_value = metadata
                repair(src, dcp, out)
            with safe_open(out/'model.safetensors', framework='pt') as f:
                self.assertTrue(torch.equal(f.get_tensor(key), master.bfloat16()))
                self.assertTrue(torch.equal(f.get_tensor('other.weight'), other))
            with safe_open(src/'model.safetensors', framework='pt') as f:
                self.assertEqual(f.get_tensor(key).count_nonzero().item(), 0)
            self.assertEqual(inspect(out)['suspicious_tensors'], 0)
            with self.assertRaisesRegex(ValueError, 'must not exist'):
                repair(src, dcp, out)

    def test_rejects_wrong_dcp_before_creating_output(self):
        with tempfile.TemporaryDirectory() as d:
            src, dcp, out, key, master, other, metadata = self.fixture(Path(d))
            save_file({key: torch.ones(4,8,dtype=torch.bfloat16)*1e-20}, src/'model.safetensors')
            with patch('repair_hf_router_from_dcp.FileSystemReader') as reader:
                reader.return_value.read_metadata.return_value = metadata
                with self.assertRaisesRegex(ValueError, 'does not match'):
                    repair(src, dcp, out)
            self.assertFalse(out.exists())


if __name__ == '__main__':
    unittest.main()
