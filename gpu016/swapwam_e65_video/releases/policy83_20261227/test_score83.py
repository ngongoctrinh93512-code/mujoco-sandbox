"""E83 scorer tests, all perturbations in memory. Never creates test episodes on disk."""
from score83 import *
from copy import deepcopy
import unittest
def toy(kind,choice):
    data={'variant':kind}
    for j,t in enumerate(choice):
        b=np.zeros((5,24));b[int(t),0]=1.0
        data[str(j)]=dict(coef=b.tolist(),center=[0.]*23,scale=[1.]*23,counts=[3]*5,n=15)
    return data
class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a=read('sample/R6259961758_p10.json');cls.b=read('sample/R6259961758_p04.json')
        with open('run/jobs.csv') as f:cls.job=next(r for r in csv.DictReader(f) if r['case']==cls.a['case'])
    def test_real_recordings(self):
        for r in [self.a,self.b]:
            pol=r['arm'][1:]
            self.assertEqual(episode(r,self.job,pol),episode(r,self.job,toy('video',pol)))
        self.assertEqual(aligned(self.a,self.b),437)
        self.assertIsNone(aligned(self.a,deepcopy(self.a)))
    def test_bad_prefix(self):
        v=deepcopy(self.a);v['log'][436][1]='e'*64
        with self.assertRaises(AssertionError):aligned(v,self.b)
        v=deepcopy(self.a);v['decisions'][0]['z'][2]+=1
        with self.assertRaises(AssertionError):aligned(v,self.b)
    def test_tamper(self):
        for edit in ['cmd','clock','action','ret','kg','land','low','hash']:
            v=deepcopy(self.a)
            if edit=='cmd':v['log'][437][2]=1
            if edit=='clock':v['decisions'][1]['image_time']=1700
            if edit=='action':v['decisions'][1]['a']=4
            if edit=='ret':v['score']['undiscounted_return']+=.1
            if edit=='kg':v['spec']['kg'][0]+=1
            if edit=='land':v['records'].pop()
            if edit=='low':v['metrics']['low']=1
            if edit=='hash':v['log'][18][1]='bad'
            with self.subTest(edit=edit),self.assertRaises(AssertionError):episode(v,self.job,'10')
    def test_actions(self):
        from pilot83 import action
        for i,start in enumerate(OPTIONS):
            for t in range(5):
                a=command_sequence(start,t);x=np.r_[np.zeros(16),start]
                for k in a:
                    self.assertEqual(action(x,[1]*13,t),k)
                    x[16+(k-1)//2]+=[-.5,.5,.75,-.75,1.,-1.][k-1]
                self.assertEqual(action(x,[1]*13,t),0)
        self.assertEqual(command_sequence(OPTIONS[1],3)[:2],command_sequence(OPTIONS[1],4)[:2])
    def test_features(self):
        m={q:toy(q,'10') for q in FEATURES}
        for q,x in m.items():model_check(x,q)
        m['video']['0']['coef'][4][19]=-10
        rows=image_rows(self.a,m)
        stats=summarize_vision(rows)
        self.assertEqual(stats['same_tag_both_stages'],1)
        self.assertEqual(stats['all']['vs_video_repeat'],1)
        m['meter']['1']['coef'][0][-1]=.25
        with self.assertRaises(AssertionError):model_check(m['meter'],'meter')
    def test_failure_and_complete(self):
        # In-memory counterexample: no command before failure. Must never earn negative energy delta.
        v=deepcopy(self.a);v['metrics'].update(finished=False,delivered=0,kg=0.,failure='unconfirmed_B',wh=15.,seconds=8.)
        v.update(decisions=[],log=v['log'][:32],track=v['track'][:8],steps=32,records=v['records'][:1],receipts=[],landings=[],updates=0)
        u=-4-.5*8/128-.5*15/415
        v['score'].update(edits=[0,0,0],components={'failure':u},undiscounted_return=u)
        self.assertEqual(episode(v,self.job,'10')['finished'],0)
        x=aggregate([episode(v,self.job,'10'),episode(self.a,self.job,'10')])
        self.assertEqual(x['finished'],1)
        self.assertEqual(x['finished_wh'],self.a['metrics']['wh'])
        self.assertLess(x['all_reward'],0)
        self.assertEqual(interval([])['n'],0)
        self.assertEqual(interval([1,-2,3]),interval([1,-2,3]))
    def test_summary_pipeline(self):
        # Fixture only; in-memory replication for all pair orientations and output schemas.
        rules={k:'04' for k in ARMS};rules['fast']='10'
        models={q:toy(q,'10' if q=='video' else '04') for q in FEATURES}
        case=self.a['case'];runs={}
        for k in ARMS:
            v=deepcopy(self.a if k in ('fast','video') else self.b);v['arm']=k;runs[case,k]=v
        summary,tables=evaluate([case],{case:self.job},rules,models,runs)
        self.assertEqual(len(tables['paired']),15)
        self.assertEqual(summary['pairs']['video-fast']['wh']['mean'],0)
        self.assertGreater(summary['pairs']['video-keep']['wh']['mean'],0)
        self.assertLess(summary['pairs']['video-keep']['reward']['mean'],0)
        self.assertTrue(report(summary))
        json.dumps(summary,allow_nan=False)
if __name__=='__main__':unittest.main(verbosity=2)
