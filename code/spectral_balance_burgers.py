"""Paired dev-only spectral and loss ablations for the frozen expert PG model."""
import argparse, json, math
import torch
from torch import nn
from guided_full_burgers import (ROOT,SOURCE,PHYS,Guided,digest,cache,features,endpoint,
    CoordAttentionOperator,OperatorConfig,count_parameters,normalized_residual_map)

MODES=('control','gate','split','weight','balance','all')

class Correction(nn.Module):
    def __init__(self,src,weights,mode):
        super().__init__()
        self.head=Guided(src,True)
        self.head.load_state_dict(weights)
        self.gate=nn.Parameter(torch.zeros(())) if mode in ('gate','all') else None
        self.bands=nn.Parameter(torch.zeros(2)) if mode in ('split','all') else None
        k=torch.arange(129).float().view(1,-1,1)
        self.register_buffer('low',1/(1+(k/10)**4),persistent=False)
        self.register_buffer('k2',(2*math.pi*k)**2,persistent=False)

    def forward(self,p,i,c,s):
        delta=s*endpoint(self.head,c,True)
        if self.gate is None and self.bands is None:
            return p+delta
        # All spectral changes start at zero and preserve the initial condition.
        z=torch.fft.rfft(delta,dim=1)
        if self.gate is not None:
            response=1-torch.exp(-.02*PHYS[i]*self.k2)
            z=z*(1+.8*torch.tanh(self.gate)*response)
        if self.bands is not None:
            low=self.low*z
            gains=1+.8*torch.tanh(self.bands)
            z=gains[0]*low+gains[1]*(z-low)
        return p+torch.fft.irfft(z,n=p.size(1),dim=1)

@torch.no_grad()
def dev(data,net):
    parts=[]
    for i,nu in enumerate(PHYS):
        vals=[]
        for p,y in data['dev',i].split(64,dim=1):
            q=net(p,i,*features(p,i,True))
            l=(q-y).flatten(1).norm(dim=1)/y.flatten(1).norm(dim=1).clamp_min(1e-8)
            r=normalized_residual_map(q,nu)[0].mean((1,2))
            vals.append(torch.stack([l,r],1))
        a,b=torch.cat(vals).mean(0).tolist()
        parts.append([a,math.sqrt(b)])
    return dict(by_nu=parts,l2=sum(x[0] for x in parts)/2,pde=sum(x[1] for x in parts)/2)


def run(seed,modes,data,model,root):
    path=ROOT/f'guided_full_v2_{seed}/pde_flow.pt'
    old=torch.load(path,map_location='cpu',weights_only=True)
    assert old['source_sha']==digest(SOURCE)
    src=torch.load(ROOT/f'fm_vp_h6_{seed}/direct.pt',map_location='cpu',weights_only=True)['head']
    base=dev(data,Correction(src,old['head'],'control').cuda())
    assert abs(base['l2']-old['dev']['l2'])<1e-6
    out=root/str(seed);out.mkdir()
    log=dict(base=base,seed=seed,source=digest(SOURCE),parent=digest(path),runs={})
    print(seed,'base',base,flush=True)
    for mode in modes:
        net=Correction(src,old['head'],mode).cuda()
        params=count_parameters(model)+count_parameters(net)
        assert params<=503309
        groups=[dict(params=net.head.parameters(),lr=.00025)]
        extra=[x for x in (net.gate,net.bands) if x is not None]
        if extra: groups.append(dict(params=extra,lr=.003))
        opt=torch.optim.AdamW(groups)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,500)
        torch.manual_seed(seed+800)
        order=[torch.randperm(8000,device='cuda').view(500,16) for _ in PHYS]
        weights=(.25,.75) if mode in ('weight','all') else (.5,.5)
        lam=[torch.tensor(.01,device='cuda') for _ in PHYS]
        rows=[];best=float('inf');stale=0
        log['runs'][mode]=dict(params=params,weights=weights,rows=rows)
        for j in range(500):
            opt.zero_grad()
            for i,nu in enumerate(PHYS):
                p,y=data['train',i].index_select(1,order[i][j])
                c,s=features(p,i,True)
                q=net(p,i,c,s)
                fit=((q-y)/s).square().mean()
                phys=normalized_residual_map(q,nu)[0].mean()
                if mode in ('balance','all') and j%10==0:
                    def norm(loss):
                        g=torch.autograd.grad(loss,net.head.b.weight,retain_graph=True)[0]
                        return g.norm().detach()
                    ratio=(.1*norm(fit)/(norm(phys)+1e-10)).clamp(.0001,.05)
                    lam[i]=.85*lam[i]+.15*ratio
                target=(y-p)/s
                t=torch.rand(len(p),1,1,device='cuda')
                eps=.05*torch.randn_like(p);eps[:,:,0]=0
                v=net.head(c,t*target+(1-t)*eps,t)
                fm=(v-target+eps).square().mean()
                (weights[i]*(fit+.25*fm+lam[i]*phys)).backward()
            opt.step();sched.step()
            if (j+1)%100: continue
            row=dict(step=j+1,lam=[x.item() for x in lam],spectral=[x.detach().tolist() for x in extra],**dev(data,net))
            assert math.isfinite(row['l2']+row['pde'])
            rows.append(row)
            print(seed,mode,j+1,row['l2'],row['by_nu'][1][0],row['pde'],flush=True)
            if row['l2']<best:
                best,stale=row['l2'],0
                torch.save(dict(net=net.state_dict(),mode=mode,seed=seed,dev=row,parent=log['parent']),out/(mode+'.pt'))
            else: stale+=1
            (out/'dev.json').write_text(json.dumps(log,indent=2))
            if stale>=3: break

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--name',required=True)
    ap.add_argument('--seeds',type=int,nargs='+',default=[281])
    ap.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    args=ap.parse_args()
    root=ROOT/args.name;root.mkdir(exist_ok=False)
    ck=torch.load(SOURCE,map_location='cpu',weights_only=False)
    model=CoordAttentionOperator(OperatorConfig(**ck['operator'])).cuda().eval().requires_grad_(False)
    model.load_state_dict(ck['state_dict'])
    data=cache(model,8000,0)
    for seed in args.seeds: run(seed,args.modes,data,model,root)
