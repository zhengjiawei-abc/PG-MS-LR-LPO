"""Periodic 1D Burgers, PDEBench 256 x 101. Public input is the dataset label, not nu/pi."""
import math
import torch
from torch import nn


def cole_hopf(x):
    if x.ndim!=2 or x.shape[1]!=256 or not x.is_floating_point():
        raise ValueError('expected floating [batch,256] initial condition')
    nu=.1/math.pi
    u=x.double(); mean=u.mean(1,keepdim=True)
    k=torch.arange(129,device=x.device,dtype=u.dtype)*2*math.pi
    modes=torch.fft.rfft(u-mean)
    modes[:,0]=0; modes[:,-1]=0
    potential=torch.fft.irfft(modes/(1j*k.clamp_min(1)),n=256)
    logphi=-potential/(2*nu)
    phi=(logphi-logphi.amax(1,keepdim=True)).exp()
    t=torch.arange(1,101,device=x.device,dtype=u.dtype)*.02
    # Solve heat equation in the frame translating with the conserved mean.
    z=torch.fft.rfft(phi)[:,None,:]*torch.exp(-nu*t[:,None]*k.square()-1j*mean[:,:,None]*t[:,None]*k)
    val=torch.fft.irfft(z,n=256)
    dx=torch.fft.irfft(z*(1j*k),n=256)
    if not (val>1e-13).all():
        raise FloatingPointError('ill-conditioned Cole-Hopf denominator')
    field=mean[:,:,None]-2*nu*dx/val
    return torch.cat([x[:,:,None],field.transpose(1,2).to(x.dtype)],2)


class BurgersHybrid(nn.Module):
    def __init__(self, backbone, correction):
        super().__init__()
        self.backbone=backbone
        self.correction=correction

    def forward(self,x,label):
        from guided_full_burgers import features,NU
        labels=torch.as_tensor(label,dtype=torch.float64,device=x.device).expand(x.shape[0])
        low=(labels-.01).abs()<1e-8
        high=(labels-.1).abs()<1e-8
        if not (low|high).all():
            raise ValueError('only PDEBench labels 0.01 and 0.1 are supported')
        out=x.new_empty((len(x),256,101))
        if low.any():
            v=x[low]
            p=self.backbone.forward_grid(v,viscosity=v.new_full((len(v),),NU))
            out[low]=self.correction(p,0,*features(p,0,True))
        if high.any():
            out[high]=cole_hopf(x[high])
        return out


def load_hybrid(seed=281,device='cuda'):
    from spectral_balance_burgers import Correction,ROOT,SOURCE,CoordAttentionOperator,OperatorConfig,digest
    import json
    parent=ROOT/f'guided_full_v2_{seed}/pde_flow.pt'
    direct=ROOT/f'fm_vp_h6_{seed}/direct.pt'
    folder=ROOT/'expert_balance_v4'/str(seed)
    log=json.loads((folder/'gate_3.json').read_text())
    assert log['hashes']==dict(source=digest(SOURCE),parent=digest(parent),direct=digest(direct))
    ck=torch.load(SOURCE,map_location='cpu',weights_only=False)
    model=CoordAttentionOperator(OperatorConfig(**ck['operator']))
    model.load_state_dict(ck['state_dict'])
    old=torch.load(parent,map_location='cpu',weights_only=True)
    src=torch.load(direct,map_location='cpu',weights_only=True)['head']
    net=Correction(src,old['head'],'gate' if log['best']['step'] else 'control')
    if log['best']['step']:
        state=torch.load(folder/'gate_3.pt',map_location='cpu',weights_only=True)
        assert state['dev']==log['best']
        net.load_state_dict(state['net'])
    return BurgersHybrid(model,net).to(device).eval()
