"""Warm-start paired Burgers residual ablation. No test access."""
import argparse, hashlib, json, math
import torch
from torch import nn
from flow_diffusion_burgers import (ROOT,SOURCE,NU,Head,condition,cache,evaluate,correct,
    CoordAttentionOperator,OperatorConfig,count_parameters,normalized_residual_map)
from pde_residual_1d import pde_derivative_fields


PHYS=(NU,.1/math.pi)

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Guided(Head):
    def __init__(self,src,physics):
        super().__init__()
        self.physics=physics
        self.load_state_dict(src)
        if physics:
            old=self.a
            self.a=nn.Conv2d(8,6,3)
            with torch.no_grad():
                self.a.weight.zero_()
                self.a.weight[:,:7].copy_(old.weight)
                self.a.bias.copy_(old.bias)

    def forward(self,c,z,t):
        if not self.physics:
            return super().forward(c,z,t)
        # Insert the extra channel last, preserving pretrained kernel order.
        return super().forward(torch.cat((c[:,:5],z[:,None]),1),t.expand_as(z),c[:,5])


def features(p,i,physics):
    c,s=condition(p,i)
    if physics:
        nu=PHYS[i]
        r=pde_derivative_fields(p,'burgers',1.,nu=nu)[0]
        # Diagonal diffusion scale: express the residual in correction units.
        f=(r/(s*(50+2*nu*p.size(1)**2))).clamp(-4,4)
        c=torch.cat((c,f[:,None]),1)
    return c,s


def endpoint(head,c,flow):
    z=torch.zeros_like(c[:,0])
    v=head(c,z,z.new_zeros(()))
    if not flow:
        return v
    return .5*(v+head(c,.5*v,z.new_tensor(.5)))


@torch.no_grad()
def score(data,head,flow,legacy=False):
    metrics=[]
    for i,nu in enumerate(PHYS):
        parts=[]
        for p,y in data['dev',i].split(64,dim=1):
            if legacy:
                from guided_flow_burgers import features as old_features
                c,s=old_features(p,i,head.physics)
            else:
                c,s=features(p,i,head.physics)
            q=p+s*endpoint(head,c,flow)
            err=(q-y).flatten(1).norm(dim=1)/y.flatten(1).norm(dim=1).clamp_min(1e-8)
            parts.append(torch.stack([err,normalized_residual_map(q,nu)[0].mean((1,2))],1))
        l,r=torch.cat(parts).mean(0).tolist()
        metrics.append([l,math.sqrt(r)])
    return dict(by_nu=metrics,l2=sum(x[0] for x in metrics)/2,pde=sum(x[1] for x in metrics)/2)


def run(seed,steps,name,data,model):
    out=ROOT/name
    out.mkdir(exist_ok=False)
    path=ROOT/f'fm_vp_h6_{seed}/direct.pt'
    src=torch.load(path,map_location='cpu',weights_only=True)
    assert src['source_sha256']==digest(SOURCE) and src['mode']=='direct'
    base=score(data,Guided(src['head'],False).cuda(),False)
    assert abs(base['l2']-src['dev']['l2'])<1e-6
    report=dict(seed=seed,steps=steps,base=base,source_sha=digest(SOURCE),head_sha=digest(path),runs={})
    report.update(physics=PHYS,train_per_nu=8000)
    old=ROOT/f'guided_v1_{seed}/pde_flow.pt'
    if old.exists():
        previous=torch.load(old,map_location='cpu',weights_only=True)
        prior=Guided(src['head'],True).cuda()
        prior.load_state_dict(previous['head'])
        report['legacy_rescored']=score(data,prior,True,legacy=True)
        assert abs(report['legacy_rescored']['l2']-previous['dev']['l2'])<1e-6
    print('start',base,flush=True)
    for mode in ('pde_flow','pde'):
        physics=mode.startswith('pde')
        flow='flow' in mode
        head=Guided(src['head'],physics).cuda()
        params=count_parameters(model)+count_parameters(head)
        assert params<=503309
        opt=torch.optim.AdamW(head.parameters(),lr=.0006)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps)
        gen=torch.Generator(device='cuda').manual_seed(seed+500)
        torch.manual_seed(seed+500)
        best,stale=base['l2'],0
        rows=[]
        report['runs'][mode]=dict(params=params,history=rows)
        order=[None,None]
        for step in range(1,steps+1):
            opt.zero_grad()
            for i in range(2):
                pos=(step-1)%500
                if pos==0:
                    order[i]=torch.randperm(8000,device='cuda',generator=gen).view(500,16)
                ids=order[i][pos]
                p,y=data['train',i].index_select(1,ids)
                c,s=features(p,i,physics)
                target=(y-p)/s
                pred=endpoint(head,c,flow)
                loss=(pred-target).square().mean()
                if flow:
                    t=torch.rand(len(p),1,1,device='cuda')
                    # Linear conditional transport from a narrow Gaussian to the residual.
                    eps=.05*torch.randn_like(p)
                    eps[:,:,0]=0
                    z=t*target+(1-t)*eps
                    v=head(c,z,t)
                    loss=loss+.25*(v-(target-eps)).square().mean()
                    if mode.endswith('noise'):
                        # Noise reconstruction on a separate VP diffusion path.
                        a,b=(t*math.pi/2).sin(),(t*math.pi/2).cos()
                        noisy=a*target+b*eps
                        clean=head(c,noisy,-1-t)
                        loss=loss+.1*((noisy-a*clean)-b*eps).square().mean()
                if physics:
                    q=p+s*pred
                    loss=loss+.01*normalized_residual_map(q,PHYS[i])[0].mean()
                (.5*loss).backward()
            opt.step(); sched.step()
            if step%100 and step!=steps:
                continue
            row=dict(step=step,**score(data,head,flow))
            assert math.isfinite(row['l2']+row['pde'])
            rows.append(row)
            print(mode,step,row['l2'],row['pde'],flush=True)
            if row['l2']<best:
                best,stale=row['l2'],0
                torch.save(dict(head=head.state_dict(),mode=mode,seed=seed,source_sha=digest(SOURCE),dev=row),out/(mode+'.pt'))
            else:
                stale+=1
            (out/'dev.json').write_text(json.dumps(report,indent=2))
            if stale>=3:
                break

if __name__=='__main__':
    ck=torch.load(SOURCE,map_location='cpu',weights_only=False)
    model=CoordAttentionOperator(OperatorConfig(**ck['operator'])).cuda().eval().requires_grad_(False)
    model.load_state_dict(ck['state_dict'])
    data=cache(model,8000,0)
    for seed in (281,283,293):
        run(seed,1000,f'guided_full_v2_{seed}',data,model)
