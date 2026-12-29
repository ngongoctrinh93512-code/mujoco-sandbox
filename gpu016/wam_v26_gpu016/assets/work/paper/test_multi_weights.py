"""Offline fixtures only. No real weight paths, subprocesses or connections."""
import io, json, os, tempfile, types, unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch
import multi_weights as m

class Checks(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root=Path(tmp.name)
        cfg=patch.multiple(m,P=root,OUT=root/'stage',BLOCK=32,SLICE=8,GAP=3)
        cfg.start()
        self.addCleanup(cfg.stop)
        m.OUT.mkdir()
        captured=redirect_stdout(io.StringIO())
        captured.__enter__()
        self.addCleanup(captured.__exit__,None,None,None)
        self.parts=root/'assets/vta/model_state.pt.parts'
        self.parts.mkdir(parents=True)
        self.orig=self.parts/'0'
        self.orig.write_bytes(bytes(range(32)))
        self.total=32*11+13
        fake=patch.dict(m.PIN,{'vta':('test-repo',self.total,'b'*64)})
        fake.start()
        self.addCleanup(fake.stop)
        idx=patch.object(m.vr,'index',return_value=[('vta/model_state.pt',self.total,'sha256','b'*64)])
        idx.start()
        self.addCleanup(idx.stop)
        self.t=m.Tail('vta')

    def fill(self,k):
        for j,p,n in self.t.slices(k):
            p.write_bytes(bytes([j])*n)

    def test_tail_and_resume(self):
        job=next(self.t.tasks(set()))
        self.assertEqual(job[:3],('vta',11,0))
        self.assertEqual(job[4:6],(352,359))
        job[3].write_bytes(b'abc')
        self.assertEqual(next(self.t.tasks(set()))[4:6],(355,359))
        self.assertEqual(next(self.t.tasks({job[:3]}))[4:6],(360,364))
        self.fill(11)
        self.assertEqual(next(self.t.tasks(set()))[:3],('vta',10,0))
        self.assertEqual((self.parts/'11').read_bytes(),bytes(8)+b'\1'*5)
        self.assertEqual(self.orig.read_bytes(),bytes(range(32)))
        self.assertEqual(m.Tail('vta').owned,{11})

    def test_reserved_space(self):
        (self.parts/'6.header').write_bytes(b'pending')
        self.assertEqual({x[1] for x in self.t.tasks(set())},{10,11})
        self.fill(10)
        (self.parts/'7.part').write_bytes(b'busy')
        self.t.publish(10)
        self.assertFalse((self.parts/'10').exists())
        self.assertEqual((self.parts/'7.part').read_bytes(),b'busy')

    def test_atomic_race(self):
        self.fill(11)
        original=os.link
        def competing(src,dst):
            dst.write_bytes(b'other-writer')
            return original(src,dst)
        with patch.object(m.os,'link',competing):
            self.t.publish(11)
        self.assertEqual((self.parts/'11').read_bytes(),b'other-writer')
        self.assertFalse(self.t.owned)
        self.assertTrue((self.t.staging/'11.0.data').exists())

    def test_guard_headers(self):
        h='HTTP/1.1 302 Found\r\n\r\nHTTP/2 206\r\nContent-Range: bytes 4-15/20\r\n\r\n'
        self.assertTrue(m.acceptable(h,4,15,20,'b'*64))
        for bad in (h.replace('206','200'),h.replace('4-15','5-15'),h.replace('20\r\n\r\n','19\r\n\r\n'),
                    h.replace('Content-Range','Content-Encoding: gzip\r\nContent-Range'),
                    h.replace('Content-Range','Content-Type: text/html\r\nContent-Range'),
                    h.replace('Content-Range','X-Linked-ETag: "'+'c'*64+'"\r\nContent-Range')):
            self.assertFalse(m.acceptable(bad,4,15,20,'b'*64))

    def test_partial_and_wrong_range(self):
        job=next(self.t.tasks(set()))
        def mock_fetch(cmd,stdout,**kw):
            stdout.write(b'1234')
            return types.SimpleNamespace(returncode=28,stderr=b'HTTP/2 206\r\ncontent-range: bytes 352-359/365\r\n\r\n')
        with patch.object(m.subprocess,'run',mock_fetch):
            self.assertEqual(m.receive(job,'fake.invalid')[0],4)
            resumed=next(self.t.tasks(set()))
            self.assertEqual(resumed[4],356)
            self.assertEqual(m.receive(resumed,'fake.invalid')[0],0)
        self.assertEqual(job[3].read_bytes(),b'1234')
        self.assertEqual(list(self.parts.iterdir()),[self.orig])

    def test_stop_after_assembly(self):
        self.fill(11)
        self.t.file.with_suffix('.pt.assembling').write_bytes(b'busy')
        self.assertEqual(list(self.t.tasks(set())),[])
        self.t.publish(11)
        self.assertFalse((self.parts/'11').exists())

if __name__=='__main__':unittest.main()
