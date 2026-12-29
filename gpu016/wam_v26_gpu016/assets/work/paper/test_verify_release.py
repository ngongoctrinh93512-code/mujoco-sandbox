"""Offline synthetic-release tests. Run python -B test_verify_release.py."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
if __package__:
    from . import verify_release as vr
else:
    import verify_release as vr


def entry(name, content, lfs=True):
    d = dict(rfilename=name,size=len(content))
    if lfs:
        d['lfs'] = dict(sha256=hashlib.sha256(content).hexdigest())
    else:
        d['blobId'] = hashlib.sha1(f'blob {len(content)}\0'.encode()+content).hexdigest()
    return d


class SyntheticRelease(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.assets = self.root/'assets'
        for name,scope,rev in vr.REPOS:
            records = [entry('../outside',b'x'),entry('.hidden',b'x')]
            if scope in ('vta','pretrain'):
                records.append(entry('model_state.pt',b'test'))
            elif scope == 'front':
                records += [entry('vae/a.txt',b'c',False),entry('other/a.txt',b'x')]
            else:
                records += [entry(s,b'x') for s in (*vr.SHARDS,'shards/samples-00001.tar')]
            (self.root/name).write_text(json.dumps(dict(sha=rev,siblings=records)))
        for name, *_ in vr.index(self.root):
            file = self.assets/name
            file.parent.mkdir(parents=True,exist_ok=True)
            file.write_bytes(b'test' if name.endswith('.pt') else b'c' if name.endswith('.txt') else b'x')

    def test_quick_never_loads(self):
        with patch.object(vr,'inspect_model') as check:
            report = vr.verify(self.root)
            self.assertEqual(report['summary']['counts']['size_only'],3+len(vr.SHARDS))
            self.assertEqual(report['summary']['verified_bytes'],0)
            check.assert_not_called()

    def test_only_matching_model_is_inspected(self):
        with patch.object(vr,'inspect_model',return_value={'status':'inspected'}) as inspect:
            (self.assets/'vta/model_state.pt').write_bytes(b'bad!')
            result = vr.verify(self.root,full=True)
            self.assertEqual(result['summary']['counts']['verified'],2+len(vr.SHARDS))
            self.assertEqual(result['summary']['counts']['hash_fail'],1)
            self.assertEqual(result['checkpoints']['vta/model_state.pt']['status'],'not_verified')
            inspect.assert_called_once()

    def test_partial_deduplication_and_git(self):
        dst = self.assets/'vta/model_state.pt'
        dst.unlink()
        parts = Path(str(dst)+'.parts')
        parts.mkdir()
        (parts/'0').write_bytes(b'te')
        (parts/'0.part').write_bytes(b'te')
        (parts/'1.part').write_bytes(b's')
        (parts/'1.new').write_bytes(b't')
        Path(str(dst)+'.assembling').write_bytes(b'tes')
        (self.assets/'front/vae/a.txt').unlink()
        with patch.object(vr,'CHUNK',2):
            r = vr.verify(self.root,full=True,check_torch=False)
            self.assertEqual(r['summary']['counts']['missing'],1)
            self.assertEqual(r['scopes']['vta']['completed_bytes'],2)
            self.assertEqual(r['scopes']['vta']['downloaded_bytes'],3)
            (parts/'1.header').write_text('Content-Range: bytes 3-3/4')
            r = vr.verify(self.root,full=True,check_torch=False)
            self.assertEqual(r['scopes']['vta']['downloaded_bytes'],4)
            self.assertEqual(r['summary']['counts']['partial'],1)
            self.assertEqual(r['summary']['verified_bytes'],4+len(vr.SHARDS))

    def test_reject_wrong_revision(self):
        self.assertTrue(vr.verify(self.root,full=True,check_torch=False)['summary']['all_verified'])
        (self.root/vr.REPOS[0][0]).write_text('{"sha":"not_pinned"}')
        with self.assertRaises(ValueError):
            vr.verify(self.root,full=True,check_torch=False)


if __name__ == '__main__':
    unittest.main(verbosity=2)
