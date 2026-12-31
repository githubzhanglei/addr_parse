"""Check/apply the upstream patch, then verify every required module by normalized SHA256."""
import argparse, hashlib, json, os, subprocess
from pathlib import Path
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--verify-only',action='store_true')
    a=ap.parse_args()
    base=Path(__file__).resolve().parents[1]
    patch=base/'patches/gtbert_pointer_v2.patch'
    if not a.verify_only:
        # An enclosing work tree must not redirect paths in this standalone archive.
        env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(a.root.resolve().parent))
        for key in ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE'):
            env.pop(key, None)
        subprocess.run(['git','apply','--unidiff-zero','--check',str(patch)],cwd=a.root,env=env,check=True)
        subprocess.run(['git','apply','--unidiff-zero',str(patch)],cwd=a.root,env=env,check=True)
    expected=json.loads((base/'patches/expected_patched_sha256.json').read_text())
    for name,digest in expected.items():
        raw=(a.root/name).read_text(encoding='utf-8-sig').replace('\r\n','\n').encode('utf-8')
        if hashlib.sha256(raw).hexdigest()!=digest:
            raise ValueError('Patched module hash mismatch: '+name)
    print('UPSTREAM_MODULE_HASHES_OK',len(expected))
if __name__=='__main__': main()
