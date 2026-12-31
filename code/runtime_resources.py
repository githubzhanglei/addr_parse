"""Explicit local model resources. No network access or credentials."""
import os
import sys
from pathlib import Path
# Offline examples import the matching helpers without loading model resources.
_configured = os.environ.get('ADDR_RESOURCES', '').strip()
ROOT = Path(_configured or 'resources').resolve()
GT = ROOT / 'GTBERT-Pointer-main'
TOKENIZER = ROOT / 'bert-base-chinese'
ADMIN = ROOT / 'Administrative_divisions_level1_5'
def enable_upstream():
    if not _configured or ROOT.is_relative_to(Path(__file__).resolve().parents[1]):
        raise RuntimeError('Set ADDR_RESOURCES to the external resources directory described in README.md.')
    if not (GT / 'data_processing/span_alignment_v2.py').is_file():
        raise RuntimeError('Prepare the upstream source and apply the patch; see README.md.')
    if str(GT) not in sys.path:
        sys.path.insert(0, str(GT))


def fresh_run_folder(path):
    """Reserve a new or empty directory. Checkpoints may change within this run."""
    folder = Path(path)
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError("Use an empty output directory for each model run.")
    return folder


def require_cache(dataset, *parts):
    folder = GT / "result" / f"{dataset}_repro_paperconfig_20260613_run1" / "cache"
    if any(not (folder / name).is_file() or not (folder / name).stat().st_size for name in parts):
        raise RuntimeError(f"Incomplete {dataset} cache. Finish build_public_caches.py before model use.")
    return folder
