"""Check saved actor probabilities on CPU and verify predictions and logs before publication."""
from transfer_train import *
from pathlib import Path
def check():
    torch.set_num_threads(1)
    obj=json.load(open(E/'actors.json'))
    for mode,data in obj.items():
        tr,te,*_=load_features(mode)
        weights=torch.load(E/f'actor_{mode}.pt',weights_only=True,map_location='cpu')
        net=Actor(tr[0].shape[1],tr[2].shape[2]).eval()
        assert len(weights)==5
        p=[]
        with torch.no_grad():
            for w in weights:
                net.load_state_dict(w)
                p.append(net(*[torch.Tensor(x) for x in te])[0].softmax(1).numpy())
        avg=np.mean(p,axis=0)
        err=abs(avg-np.array(data['probabilities'])).max()
        assert np.array_equal(avg.argmax(1),data['actions']) and err<.001
        print(mode,len(avg),err)
if __name__=='__main__':check()

