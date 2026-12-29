"""Standard-library tests including 5 Hz prefix invariance and late/missing updates."""
import unittest
from echo_stream import EchoStream

class TestEcho(unittest.TestCase):
    def test_prefix(self):
        def run(suffix):
            obs=EchoStream()
            obs.push(0,0.,0.,1.,20.)
            obs.push(.2,15.,0.,6.5,10.)
            obs.finish()
            history=[]
            for i in range(21):
                x=i*2.
                height=10. if i<=4 else suffix
                t=1+i*.2
                obs.push(t,x,0.,height,10.)
                history.append(obs.predict(1,now=t))
            return history
        a,b=run(-30.),run(20.)
        self.assertEqual(a[:5],b[:5])
        self.assertNotEqual(a[5:],b[5:])
        self.assertEqual(a[3]['source'],'local')
        self.assertEqual(a[3]['surface'],6.5)
        self.assertEqual(a[4]['source'],'hold')  # exactly 3 m is outside
        self.assertEqual(a[0]['pose_ready'],False)
    def test_gaps(self):
        obs=EchoStream()
        obs.push(0,0,0,None,None)
        self.assertEqual(obs.predict()['hold_state'],'missing')
        obs.push(.2,0,0,4,10)
        obs.push(1.2,0,0,None,None)
        self.assertEqual(obs.predict()['source'],'hold')
        self.assertFalse(obs.predict()['pose_ready'])
        obs.push(1.4,0,0,100,60.)
        z=obs.predict()
        self.assertEqual(z['hold_state'],'expired')
        self.assertEqual(z['source'],'unknown')
        self.assertIsNone(z['surface'])
        with self.assertRaises(ValueError): obs.predict(now=1.6)
        with self.assertRaises(ValueError): obs.push(1.4,0,0,4,10)
        obs.finish()
        with self.assertRaises(ValueError): obs.push(.2,0,0,4,10)
        obs.push(2.,0,0,None,None)
        self.assertEqual(obs.predict()['hold_state'],'missing')
    def test_holdoff(self):
        obs=EchoStream()
        for i in range(100):
            obs.push(i*.2,0,0,4,10)
            self.assertIsNone(obs.predict()['local'])
        obs.push(20.,0,0,7,10)
        self.assertEqual(obs.predict()['local'],4)
        self.assertEqual(obs.predict()['hold'],7)
    def test_max_five(self):
        obs=EchoStream()
        for i in range(6):
            obs.push(i,0,0,i,10)
            obs.finish()
        for i in range(6):
            obs.push(6+i*.2,0,0,None,None)
        p=obs.predict()
        self.assertEqual((p['n'],p['surface'],p['hold_state']),(5,3,'missing'))
        self.assertFalse(p['stable'])

if __name__=='__main__':unittest.main()
