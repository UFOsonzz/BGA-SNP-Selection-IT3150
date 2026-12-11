"""Restore either an uploaded ZIP or Kaggle's automatically expanded dataset."""
from pathlib import Path
import shutil
import zipfile


def restore_checkpoint(inputs, output, shard):
    inputs,output=Path(inputs),Path(output)
    archives=list(inputs.rglob('checkpoint-'+shard+'.zip'))
    if archives:
        assert len(archives)==1,archives
        with zipfile.ZipFile(archives[0]) as z:
            assert z.testzip() is None
            assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist())
            z.extractall(output)
        source=archives[0]
    else:
        roots=[p.parent for p in inputs.rglob('protocol.json')
            if p.parent.name=='raw' and p.parent.parent.name=='week6'
            and any('checkpoint-'+shard+'-' in part for part in p.parts)]
        assert len(roots)==1,f'Expected exactly one expanded checkpoint for {shard}: {roots}'
        source=roots[0]
        shutil.copytree(source,output/'results/week6/raw',dirs_exist_ok=True)
    raw=output/'results/week6/raw'
    assert (raw/'protocol.json').is_file() and (raw/'split_manifest.json').is_file()
    return source,len(list(raw.glob('*/complete.json')))
