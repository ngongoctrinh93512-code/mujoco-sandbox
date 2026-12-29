"""Same locked models and inputs. Retain four spatial regions per latent frame."""
import sys,numpy as np
import cmdp_vision_server as service
def predict(model,cache,keys,x):
    import torch
    with torch.no_grad():
        h,r=(torch.cat([cache[k][i] for k in keys]) for i in (0,1))
        state=torch.from_numpy(x[:,:14].copy()).to(service.DEVICE)
        act=torch.from_numpy(x[:,14:].copy()).reshape(-1,16,7).to(service.DEVICE)
        f,y=model.predict_future(r,h,True,state,act)
        assert f.shape==(len(keys),48,4,8,16)
        # Use a common history anchor for both methods. No future frame is read.
        a=torch.cat([h[:,:,-1:].float(),f.float()],2)
        blocks=[a[:,:,:,:4,4:12],a[:,:,:,4:,4:12],a[:,:,:,:,:4],a[:,:,:,:,12:]]
        local=torch.stack([b.mean(dim=(-1,-2)) for b in blocks],dim=-1).flatten(1)
        out=torch.cat([y.float(),local],dim=1).contiguous().cpu().numpy()
        assert out.shape==(len(keys),1216) and np.isfinite(out).all()
        return out
if __name__=='__main__':
    service.predict=predict
    service.main(int(sys.argv[1]))
