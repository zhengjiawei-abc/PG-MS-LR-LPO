import json, statistics as st, torch
from pathlib import Path
from fullgrid import f,correct,load_cache,gather_fields,PHYS,normalized_residual_map,digest,SOURCE,OUT
from compact_v10 import DATA_01_FULL
from adaptive_multiviscous import AdaptiveMultiViscous
from multiviscous import MultiViscous

def load(p): return torch.load(p,map_location='cpu',weights_only=True)
def data(split,n): return gather_fields(load_cache(DATA_01_FULL/(split+'.cache.npy'),n),torch.arange(n)).cuda()[...,0].contiguous()
@torch.no_grad()
def cache(y):
    p=torch.empty_like(y)
    for t,z in zip(y.split(32),p.split(32)):
        x=t[:,:,0]; z.copy_(correct(h,m.forward_grid(x,viscosity=x.new_full((len(x),),.1)),x,1))
    return p

def metrics(q,t):
    e=(q-t).flatten(1).norm(dim=1)/t.flatten(1).norm(dim=1).clamp_min(1e-8)
    r=normalized_residual_map(q,PHYS[1])[0].mean((1,2))
    return torch.stack((e,r),1)
@torch.no_grad()
def score(net,p,t):
    net.eval(); parts=[]
    for x,y in zip(p.split(32),t.split(32)):
        q=net(x); assert torch.equal(q[:,:,0],y[:,:,0]) and torch.isfinite(q).all()
        parts.append(metrics(q,y))
    a=torch.cat(parts).double().mean(0); return [a[0].item(),a[1].sqrt().item()]

def train(seed,w):
    d=root/f's{seed}_w{w}';d.mkdir();torch.manual_seed(seed)
    gen=torch.Generator(device='cuda').manual_seed(seed)
    net=AdaptiveMultiViscous().cuda();net.load_state_dict(bundle['readout'],strict=False)
    net.requires_grad_(False);net.conditioner.requires_grad_(True)
    with torch.no_grad(): torch.testing.assert_close(net(dp[:8]),base(dp[:8]),atol=1e-7,rtol=0)
    opt=torch.optim.AdamW(net.conditioner.parameters(),lr=.001,weight_decay=0)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,2000)
    best=initial; step=stale=0; trace=[]; path=d/'best.pt';torch.save(net.state_dict(),path)
    for n in range(1,2001):
        net.train();i=torch.randint(8000,(24,),device='cuda',generator=gen);opt.zero_grad(set_to_none=True)
        e,r=metrics(net(p[i]),y[i]).mean(0); (.5*(e+w*r)).backward()
        torch.nn.utils.clip_grad_norm_(net.conditioner.parameters(),1,error_if_nonfinite=True);opt.step();sch.step()
        if n%50:continue
        v=score(net,dp,dev);trace.append([n,*v]);stale+=1
        if v[0]<best[0]-1e-8 and v[1]<=initial[1]*1.005:
            best=v;step=n;stale=0;torch.save(net.state_dict(),path)
        if stale>=8:break
    row=dict(seed=seed,w=w,step=step,stop=n,dev=best,path=str(path),sha=digest(path))
    (d/'train.json').write_text(json.dumps(dict(**row,baseline=initial,trace=trace),indent=2));print(row,flush=True);return row

if __name__=='__main__':
    src=OUT.parent/'ceiling_joint_005/best.pt';sha=digest(src);bundle=load(src)
    root=OUT.parent/'gate_repeat_001';root.mkdir()
    m,h=f.accelerated(1);m.eval().requires_grad_(False);h.load_state_dict(bundle['head']);h.eval().requires_grad_(False)
    base=MultiViscous().cuda().eval();base.load_state_dict(bundle['readout'])
    dev=f.devdata()[1];dp=cache(dev);initial=score(base,dp,dev);print(initial,flush=True)
    assert abs(initial[0]-.007630346)<1e-6
    y=data('train',8000);p=cache(y)
    groups=[]
    for w in (.001,.004):
        rows=[train(s,w) for s in (292,293,294)]
        avg=list(map(st.mean,zip(*(r['dev'] for r in rows))))
        groups.append(dict(w=w,rows=rows,avg=avg))
    eligible=[g for g in groups if g['avg'][1]<=initial[1] and all(r['step'] for r in g['rows'])]
    pick=min(eligible or groups,key=lambda g:g['avg'][0]); print('selected',pick['w'],flush=True)
    del p,y
    out=dict(groups=groups,selected=pick['w'],baseline=initial,parent=sha,source=digest(SOURCE))
    (root/'dev.json').write_text(json.dumps(out,indent=2))
    t=data('test',1000);tp=cache(t);out['base_test']=score(base,tp,t);tests=[]
    for r in pick['rows']:
        net=AdaptiveMultiViscous().cuda();path=Path(r['path']);assert digest(path)==r['sha'];net.load_state_dict(load(path));tests.append(score(net,tp,t))
    assert digest(src)==sha
    out.update(test=tests,mean=list(map(st.mean,zip(*tests))),sd=list(map(st.stdev,zip(*tests))))
    (root/'summary.json').write_text(json.dumps(out,indent=2));print(out['base_test'],tests,out['mean'],out['sd'])
