"""Recreate reports on independent temporary copies only."""
from pathlib import Path
import tempfile,subprocess,hashlib,sys,json,shutil
r=Path('results/p2/m4b_20261230_1930')
def sha(f):
    with f.open('rb') as fd: return hashlib.file_digest(fd,'sha256').hexdigest()
file='scripts/p2/m4b_report.py'
print('bound',json.loads((r/'run_manifest.json').read_text())['code_fingerprints'][file]['sha256'])
print('current',sha(Path(file)))
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp)/r.name
    shutil.copytree(r,d)
    original=sorted(p.name for p in r.glob('m4b_*.csv'))
    for name in original: (d/name).unlink()
    for p in (d/'arch/predictions').glob('*_oof.parquet'):p.unlink()
    sub=subprocess.run([sys.executable,'-B',file,'--run-dir',str(d)],stdout=subprocess.PIPE,text=True)
    sub.check_returncode()
    for name in original:
        print(name,sha(d/name)==sha(r/name))
    for p in (r/'arch/predictions').glob('*_oof.parquet'):
        print(p.name,sha(d/p.relative_to(r))==sha(p))
    for line in (r/'checksums.txt').read_text().splitlines():
        h,name=line.split(maxsplit=1)
        assert sha(r/name)==h
    print('M4B original hashes unchanged')
