"""Verify the archived adapters and restore them into a new pipeline work directory."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent


def verify(root=ROOT):
    manifest = json.loads((root / 'checkpoints/manifest.json').read_text())
    for item in manifest['files']:
        path = root / item['path']
        if not path.is_file():
            raise FileNotFoundError(f'{path}: missing; run git lfs pull')
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b''):
                digest.update(chunk)
        if digest.hexdigest() != item['sha256']:
            raise ValueError(f'{path}: checksum mismatch; run git lfs pull')
    return manifest


def restore(work, root=ROOT):
    manifest = verify(root)
    work = work.resolve()
    # Refuse to overwrite any existing training or evaluation output.
    work.mkdir(parents=True, exist_ok=False)
    shutil.copytree(root / 'checkpoints/math/sft', work / 'sft/best')
    shutil.copytree(root / 'checkpoints/math/dpo', work / 'dpo/epoch2')
    shutil.copytree(root / 'data/dpo_pairs/math', work / 'pairs')
    (work / 'validation').mkdir()
    selection = {
        'selected': 'archived_seed57_with_nll_epoch2',
        'checkpoint': str(work / 'dpo/epoch2'),
        'source': 'provenance/math/seed57_with_nll_selection.json',
        'base_model': manifest['base_model'],
        'note': 'Restored historical selection; no new evaluation was performed.',
    }
    (work / 'validation/selection.json').write_text(json.dumps(selection, indent=2) + '\n')
    return work


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--work-dir', type=Path, default=ROOT / 'runs/math-archived')
    args = parser.parse_args()
    if args.verify_only:
        verify()
        print('Archived MATH SFT/DPO checksums: OK')
    else:
        print(f'Restored: {restore(args.work_dir)}')
        print('Use --topology-model models/Qwen3-4B with pipeline.py.')


if __name__ == '__main__':
    main()
