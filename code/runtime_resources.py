"""Explicit local model resources. No network access or credentials."""
import os
import sys
from pathlib import Path
ROOT = Path(os.environ.get('ADDR_RESOURCES', Path(__file__).resolve().parents[1] / 'resources')).resolve()
GT = ROOT / 'GTBERT-Pointer-main'
TOKENIZER = ROOT / 'bert-base-chinese'
ADMIN = ROOT / 'Administrative_divisions_level1_5'
def enable_upstream():
    if not (GT / 'data_processing/span_alignment_v2.py').is_file():
        raise RuntimeError('Prepare the upstream source and apply the patch; see README.md.')
    sys.path.insert(0, str(GT))
