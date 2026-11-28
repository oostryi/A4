import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

source=Path(__file__).with_name('colab_full.py')
if not source.exists():source=Path(__file__).with_name('a4_colab_full.py')
spec=importlib.util.spec_from_file_location('colab_full',source)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class CheckpointTests(unittest.TestCase):
 def test_resume_preserves_original_sampling_geometry(self):
  self.assertEqual(module.checked_resume_batch({'train_batch_size':8},
      {'batch_size':8,'accumulation':2}),(8,2))
 def test_resume_rejects_legacy_t4_double_batch(self):
  with self.assertRaisesRegex(ValueError,'Unsafe checkpoint'):
   module.checked_resume_batch({'train_batch_size':8},{'batch_size':4,'accumulation':4})
 def test_resume_rejects_changed_effective_batch(self):
  with self.assertRaisesRegex(ValueError,'Unsafe checkpoint'):
   module.checked_resume_batch({'train_batch_size':8},{'batch_size':8,'accumulation':4})

 def test_checkpoint_roundtrip_and_tamper_detection(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
   root=Path(temp);source=root/'source';source.mkdir();(source/'weights.bin').write_bytes(b'weights'*100)
   (source/'optimizer.pt').write_bytes(b'optimizer-state')
   (source/'tokenizer').mkdir();(source/'tokenizer/config.json').write_text('{}')
   remote=root/'remote';module.commit_tree(source,remote)
   module.restore_tree(remote,root/'restored')
   self.assertEqual((root/'restored/optimizer.pt').read_bytes(),b'optimizer-state')
   (remote/'weights.bin').write_bytes(b'corrupt')
   with self.assertRaisesRegex(ValueError,'checksum'):module.restore_tree(remote,root/'second_restore')
 def test_incomplete_snapshot_is_not_committed(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
   root=Path(temp);source=root/'missing'
   # A partially copied checkpoint does not get its final completion marker.
   source.mkdir();(source/'model.bin').write_bytes(b'model')
   previous=root/'previous';previous.mkdir();(previous/'good.bin').write_bytes(b'old-good-checkpoint')
   with patch.object(module,'write_json',side_effect=OSError('simulated Drive disconnect')):
    with self.assertRaises(OSError):module.commit_tree(source,root/'snapshot')
   self.assertFalse((root/'snapshot').exists())
   self.assertEqual((previous/'good.bin').read_bytes(),b'old-good-checkpoint')
   module.commit_tree(source,root/'snapshot')
   self.assertTrue((root/'snapshot/mirror_manifest.json').is_file())
   self.assertFalse((root/'snapshot.incomplete').exists())
 def test_cleanup_stays_in_owned_directory(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
   root=Path(temp);owned=root/'owned';owned.mkdir();outside=root/'outside';outside.mkdir()
   with self.assertRaises(ValueError):module.remove_owned(outside,owned)
   with self.assertRaises(ValueError):module.remove_owned(owned,owned)
   self.assertTrue(outside.exists())

if __name__=='__main__':unittest.main()
