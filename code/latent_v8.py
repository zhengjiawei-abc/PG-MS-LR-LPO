"""V8: spectral-state rollout with viscosity-dependent diffusion and ETD source integration."""
import math,json,torch
from torch import nn
from torch.nn import functional as F
from coord_attention_operator import LatentPseudoSpectralPDE
from burgers_common import T_FINAL,NU,count_parameters
from evolution_v7 import OUT as V7,load,metrics,rel2,data,DATA_01_FULL,DATA_001,ROOT,digest,score,forward
from guided_full_burgers import PHYS, normalized_residual_map

START=V7/'spectrum.pt'
OUT=ROOT/'latent_v8_281'
MODES=('control','diffusion','etd')

class SpectralRollout(LatentPseudoSpectralPDE):
    def __init__(self,cfg,mode):
        super().__init__(cfg)
        self.mode=mode
        self.diff_gain=nn.Parameter(torch.zeros(2))
        if mode=='etd': self.source_gain=nn.Parameter(torch.zeros(()))

    def factors(self,u0,viscosity,dt):
        # Preserve the old latent grid's frequency units, not physical coordinates.
        freq=self.frequencies[None,None,:]
        d=F.softplus(self.log_diffusion)[None,:,None]
        speed=.5*torch.tanh(self.log_advection)[None,:,None]
        # The old checkpoint uses 0.1 as the high tag and 0.01/pi as the low tag.
        if viscosity is None: viscosity=u0.new_full((len(u0),),NU)
        ratio=((viscosity.reshape(-1,1,1)-NU)/(.1-NU)).clamp(0,1)
        channel=(self.log_diffusion-self.log_diffusion.mean())/self.log_diffusion.std().clamp_min(1e-5)
        logscale=self.diff_gain[0]+self.diff_gain[1]*channel[None,:,None].tanh()
        d=d*torch.exp(ratio*2*torch.tanh(logscale))
        z=dt*(-1j*freq*speed-d*freq.square())
        E=z.exp()
        if self.mode!='etd':return E,dt
        # Gated exponential Euler: phi1(0)=1, and zero gate recovers the V7 update.
        small=z.abs()<1e-4
        phi=torch.where(small,1+z*.5+z.square()/6,torch.expm1(z)/torch.where(small,torch.ones_like(z),z))
        mix=ratio*self.source_gain.clamp(0,1)
        return E,dt*(1+mix*(phi-1))

    def rollout(self,u0,viscosity=None):
        state=self.encoder(u0)
        states=[state]
        dt=T_FINAL/((self.rollout_steps-1)*self.substeps)
        E,B=self.factors(u0,viscosity,dt)
        spec=torch.fft.rfft(state,dim=-1)*self.mask
        for _ in range(1,self.rollout_steps):
            for _ in range(self.substeps):
                rhs=torch.fft.rfft(self._nonlinear(state,viscosity),dim=-1)
                spec=(E*spec+B*rhs)*self.mask
                state=torch.fft.irfft(spec,n=self.length,dim=-1)
            states.append(state)
        return torch.stack(states,dim=-1)


def build(mode,path=None):
    m,h=load(START)
    if mode!='control':
        d=SpectralRollout(m.cfg,mode).cuda().eval().requires_grad_(False)
        missing,extra=d.load_state_dict(m.dynamics.state_dict(),strict=False)
        assert set(missing)==({'diff_gain','source_gain'} if mode=='etd' else {'diff_gain'}) and not extra
        m.dynamics=d
    if path:
        ck=torch.load(path,map_location='cpu',weights_only=True)
        assert ck['mode']==mode and ck['source']==digest(START)
        m.load_state_dict(ck['state_dict']);h.load_state_dict(ck['head'])
    return m,h


def main():
    OUT.mkdir(exist_ok=False)
    y=data(DATA_01_FULL/'train.cache.npy',8000)
    dev=data(DATA_01_FULL/'dev.cache.npy',1000)
    low=data(DATA_001/'burgers_nu0.01_dev.cache.npy',1000)
    m,h=build('control');base=metrics(m,h,dev);low0=score(m,h,low,0)
    assert abs(base['l2']-.01430186)<1e-6
    log=dict(source=digest(START),base=base,low=low0,runs={})
    print('base',base,low0,flush=True)
    order=torch.randperm(8000,generator=torch.Generator().manual_seed(1821)).cuda().view(250,32)
    with torch.no_grad():
        x=dev[:32,:,0];tags=x.new_full((32,),.1);ref=m.dynamics.rollout(x,tags)
    for mode in MODES:
        m,h=build(mode);d=m.dynamics
        with torch.no_grad():
            err=((d.rollout(x,tags)-ref).norm()/ref.norm()).item();assert err<1e-4,err
        cond=[p for k,p in m.named_parameters() if k.endswith(('viscosity_film.weight','viscosity_gain.weight','viscosity_embedding.weight'))]
        expert=list(m.grid_output_physics_refiner_experts[1].parameters())
        groups=[dict(params=cond+expert,lr=1e-7)]
        if mode!='control': groups.append(dict(params=[d.diff_gain],lr=.0005))
        if mode=='etd':groups.append(dict(params=[d.source_gain],lr=.001))
        for group in groups:
            for p in group['params']:p.requires_grad_(True)
        opt=torch.optim.AdamW(groups,weight_decay=0)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,250)
        rows=[];best=base['l2'];stale=0
        log['runs'][mode]=dict(init_rel=err,params=count_parameters(m)+count_parameters(h),rows=rows)
        for j,ids in enumerate(order,1):
            target=y.index_select(0,ids);q=forward(m,h,target[:,:,0],1)
            loss=rel2(q,target)+4e-6*normalized_residual_map(q,PHYS[1])[0].mean()
            opt.zero_grad();loss.backward();opt.step();scheduler.step()
            if mode=='etd':
                with torch.no_grad():d.source_gain.clamp_(0,1)
            if j%50:continue
            row=dict(step=j,**metrics(m,h,dev))
            if mode!='control':row['gains']=d.diff_gain.detach().tolist()
            if mode=='etd':row['mix']=d.source_gain.item()
            print(mode,j,row['l2'],row['pde'],row.get('gains'),row.get('mix'),flush=True)
            assert math.isfinite(row['l2']+row['pde'])
            rows.append(row)
            if row['l2']<best:
                best,stale=row['l2'],0
                torch.save(dict(state_dict=m.state_dict(),head=h.state_dict(),mode=mode,source=log['source'],dev=row),OUT/(mode+'.pt'))
            else:stale+=1
            (OUT/'dev.json').write_text(json.dumps(log,indent=2))
            if stale>=2:break
    assert digest(START)==log['source']

if __name__=='__main__':main()
