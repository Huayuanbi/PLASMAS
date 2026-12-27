import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from restore_checkpoints import restore, verify


class ArchiveTests(unittest.TestCase):
    def make_archive(self, root):
        files = []
        for phase in ('sft', 'dpo'):
            path = root / f'checkpoints/math/{phase}/adapter_model.safetensors'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'test fixture')
            files.append({'path': str(path.relative_to(root)),
                          'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        (root / 'data/dpo_pairs/math').mkdir(parents=True)
        (root / 'data/dpo_pairs/math/dpo_train.jsonl').write_text('{}\n')
        (root / 'checkpoints/manifest.json').write_text(json.dumps({
            'files': files, 'base_model': 'Qwen/Qwen3-4B'}))

    def test_restore_is_portable_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_archive(root)
            work = restore(root / 'run', root)
            selection = json.loads((work / 'validation/selection.json').read_text())
            self.assertTrue((Path(selection['checkpoint']) / 'adapter_model.safetensors').is_file())
            self.assertTrue((work / 'sft/best/adapter_model.safetensors').is_file())
            self.assertTrue((work / 'pairs/dpo_train.jsonl').is_file())
            with self.assertRaises(FileExistsError):
                restore(work, root)

    def test_unhydrated_lfs_pointer_fails_before_restore(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_archive(root)
            (root / 'checkpoints/math/sft/adapter_model.safetensors').write_text(
                'version https://git-lfs.github.com/spec/v1\n')
            with self.assertRaisesRegex(ValueError, 'git lfs pull'):
                restore(root / 'run', root)
            self.assertFalse((root / 'run').exists())
