from pathlib import Path
import pickle
import tempfile
import unittest

from scripts.prepare_development_split import cloud_identity, clouds, prepare


class DevelopmentSplitTests(unittest.TestCase):
    def test_split_uses_only_filenames_and_isolates_canonical_cloud_ids(self):
        train={'src':['train/a.pth','train/b.pth','train/c.pth'],
               'tgt':['train/d.pth','train/e.pth','train/f.pth'], 'rot':object()}
        validation={'src':['./train/a.npy','val/g.pth','val/h.pth'],
                    'tgt':['val/i.pth','val/j.pth','val/k.pth'], 'trans':object()}
        with tempfile.TemporaryDirectory() as folder:
            audit=prepare(train,validation,folder,train_count=1,val_count=3,seed=17)
            def load(name):
                with (Path(folder)/(name+'.pkl')).open('rb') as handle: return pickle.load(handle)
            warmup,strict_train,strict_val=load('train_pairs'),load('strict_train_pairs'),load('strict_val_pairs')
            self.assertFalse(clouds(warmup)&clouds(strict_val))
            self.assertFalse(clouds(strict_train)&clouds(strict_val))
            self.assertEqual(set(strict_train),{'src','tgt'})
            self.assertFalse(audit['real_annotations_used'])
            self.assertEqual(cloud_identity('./train/a.npy'),cloud_identity('train/a.pth'))

    def test_fully_overlapping_validation_is_rejected(self):
        pairs={'src':['train/a.pth'],'tgt':['train/b.pth']}
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError,'No cloud-disjoint'):
                prepare(pairs,pairs,folder,1,1)


if __name__=='__main__':
    unittest.main()
