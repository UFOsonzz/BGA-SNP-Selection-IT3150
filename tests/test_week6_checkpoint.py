from pathlib import Path
import sys
import tempfile
import unittest
from zipfile import ZipFile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from week6_checkpoint import restore_checkpoint


class CheckpointTests(unittest.TestCase):
    def fixture(self,raw):
        raw.mkdir(parents=True)
        (raw/'protocol.json').write_text('{}')
        (raw/'split_manifest.json').write_text('{}')
        (raw/'seldin_s42_f0').mkdir()
        (raw/'seldin_s42_f0/complete.json').write_text('{}')
        (raw/'seldin_s42_f0/scores.sqlite').write_bytes(b'checkpoint database bytes')

    def test_automatically_expanded_Kaggle_dataset(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);raw=root/'input/datasets/ufosonzz/bga-week6-checkpoint-seldin-a-20261115/results/week6/raw'
            self.fixture(raw)
            source,count=restore_checkpoint(root/'input',root/'working','seldin-a')
            self.assertEqual(count,1)
            self.assertEqual((root/'working/results/week6/raw/seldin_s42_f0/scores.sqlite').read_bytes(),b'checkpoint database bytes')

    def test_preserved_zip_dataset(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);raw=root/'source/results/week6/raw';self.fixture(raw)
            inputs=root/'input';inputs.mkdir()
            with ZipFile(inputs/'checkpoint-seldin-a.zip','w') as z:
                for p in raw.rglob('*'):
                    if p.is_file():z.write(p,p.relative_to(root/'source'))
            _,count=restore_checkpoint(inputs,root/'working','seldin-a');self.assertEqual(count,1)


if __name__=='__main__':unittest.main()
