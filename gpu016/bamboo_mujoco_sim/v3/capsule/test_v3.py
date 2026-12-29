from tracks import *
def test():
 x=np.linspace([0,0],[100,0],51);y=x.copy();y[:,1]+=5
 p=np.stack([x,y[::-1]])
 assert np.isclose(score(p,p[None])['cte'],0)
 assert np.isclose(score(p[::-1,::-1],p[None])['cte'],5)
 assert score(p[:,::-1],p[None])['frechet']>=100
 assert len(split(np.vstack([x,x[::-1],x,x[::-1]]),100))==2
 assert not split(x,100)
 assert np.allclose(arc(np.vstack([x,x[-1]])),x)
 print('6 geometric regression assertions passed')
test()
