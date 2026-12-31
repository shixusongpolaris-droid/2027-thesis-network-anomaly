"""Run DS tests with a private copy of scripts, tests and configs (two tests edit a source file)."""
from pathlib import Path
import shutil,subprocess,tempfile,sys
root=Path.cwd()
with tempfile.TemporaryDirectory(prefix='audit120c-') as tmp:
    d=Path(tmp)
    for folder in ['scripts','configs','tests']:
        shutil.copytree(root/folder,d/folder)
    for folder in ['datasets','results','docs']:
        (d/folder).symlink_to(root/folder, target_is_directory=True)
    for suite in ['test_m4b_nograph','test_m4b_nograph_temporal','test_m4b_nograph_temporal_120b','test_m4b_nograph_120b']:
        print(suite,flush=True)
        s=subprocess.run([sys.executable,'-B',str(d/'tests/p2'/f'{suite}.py'),'-v'],cwd=d)
        print('exit',s.returncode,flush=True)
        s.check_returncode()
