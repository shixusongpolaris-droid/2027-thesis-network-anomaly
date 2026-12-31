"""Check formal path recognition with a temporary root and stop at snapshot creation."""
import tempfile
from pathlib import Path
from unittest.mock import patch
import yaml
from scripts.p2 import m4b_no_service_train as train

class ReachedSnapshot(Exception):
    pass

run_id = str(yaml.safe_load(Path(train.DEFAULT_CONFIG).read_text())['output']['run_id'])
for name, extra in [('default', []), ('mismatched ID', ['--run-id','other'])]:
    with tempfile.TemporaryDirectory() as td, patch.object(train, 'ROOT', Path(td).resolve()), patch.object(
            train.nsc, 'ensure_config_snapshot', side_effect=ReachedSnapshot):
        dest=Path(td).resolve()/'results/p2'/f'm4b_no_service_{run_id}'
        try:
            train.main(['--run-dir',str(dest),'--no-snapshots',*extra])
        except SystemExit as e:
            print(name,'refused:',e,'dir created:',dest.exists())
        except ReachedSnapshot:
            print(name,'reached snapshot creation, dir created:',dest.exists(), 'expected refusal before mkdir')
