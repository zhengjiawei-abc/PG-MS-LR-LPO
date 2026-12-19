from gate_repeat_001 import *
import gate_repeat_001 as protocol
from torch import nn
import torch.nn.functional as F

class Extended(AdaptiveMultiViscous):
    def __init__(self,kind):
        super().__init__(); self.kind=kind
        if kind=='wide':
            self.conditioner[0]=nn.Linear(32,32)
        if kind=='time':
            self.local=nn.Sequential(nn.Linear(4,8),nn.SiLU(),nn.Linear(8,2))
            nn.init.zeros_(self.local[-1].weight);nn.init.zeros_(self.local[-1].bias)

    def start(self,state):
        if self.kind=='wide':
            state=state.copy(); a,b=state['conditioner.0.weight'].chunk(2,1)
            state['conditioner.0.weight']=torch.cat([F.pad(x,(0,8)) for x in (a,b)],1)
        missing,extra=self.load_state_dict(state,strict=False)
        assert not extra and all(k.startswith('local.') for k in missing)
        self.gates.requires_grad_(False)

    def forward(self,q):
        v=q.transpose(1,2).contiguous();u=torch.fft.rfft(v)[...,1:65]
        b=torch.fft.rfft(v.square())[...,1:65]*self.flux
        d=self.decay*(u[:,:-1]+b[:,:-1])+b[:,1:]-u[:,1:];total=d
        for stride in (1,2,4,8):
            total=total+F.pad(total[:,:-stride],(0,0,stride,0))*self.decay.pow(stride)
        ic=torch.fft.rfft(q[:,:,0],dim=1)[:,1:(17 if self.kind=='wide' else 9)]
        gates=self.conditioner(torch.cat((ic.real,ic.imag),1)).view(-1,4,64).tanh()
        def blend(g):
            a,c,l,r=g.unbind(1);t=self.early
            return (t*a[:,None]+(1-t)*c[:,None])*d+(t*l[:,None]+(1-t)*r[:,None])*(total-d)
        z=blend(self.gates.tanh()[None])+blend(gates)
        if self.kind=='time':
            # Shared per-mode network sees only predicted fields, never future labels.
            feat=torch.stack((u[:,1:].abs().log1p(),(10*d.abs()).log1p(),(10*total.abs()).log1p(),self.decay.expand_as(d.real)),dim=-1)
            a,c=self.local(feat).tanh().unbind(-1);z=z+a*d+c*(total-d)
        change=torch.fft.irfft(F.pad(z,(1,64)),n=256).transpose(1,2)
        return torch.cat((q[:,:,:1],q[:,:,1:]+change),2)

def fit(seed,kind):
    folder=root/f'{kind}_{seed}';folder.mkdir();torch.manual_seed(seed)
    gen=torch.Generator(device='cuda').manual_seed(seed+1000)
    net=Extended(kind).cuda();net.start(load(paths[seed]));net.eval()
    with torch.no_grad():torch.testing.assert_close(net(dp[:32]),old(dp[:32]),atol=1e-6,rtol=1e-5)
    groups=[dict(params=net.conditioner.parameters(),lr=.00005)]
    if kind=='time':groups.append(dict(params=net.local.parameters(),lr=.003))
    opt=torch.optim.AdamW(groups,weight_decay=0);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,1200)
    path=folder/'best.pt';torch.save(net.state_dict(),path);best=start;step=stale=0;trace=[]
    for n in range(1,1201):
        net.train();idx=torch.randint(8000,(24,),generator=gen,device='cuda');opt.zero_grad(set_to_none=True)
        e,r=metrics(net(p[idx]),y[idx]).mean(0);(.5*(e+.004*r)).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);opt.step();sch.step()
        if n%50:continue
        v=score(net,dp,dev);trace.append([n,*v]);stale+=1
        if v[0]<best[0]-1e-8 and v[1]<=start[1]:
            step=n;best=v;stale=0;torch.save(net.state_dict(),path)
        if stale>=8:break
    row=dict(kind=kind,seed=seed,stop=n,step=step,baseline=start,dev=best,added=sum(x.numel() for x in net.parameters())-sum(x.numel() for x in old.parameters()),sha=digest(path),parent=digest(paths[seed]))
    (folder/'train.json').write_text(json.dumps(dict(**row,trace=trace),indent=2));print(kind,seed,n,step,best,flush=True);return row

if __name__=='__main__':
    root=OUT.parent/'gate_expand_001';root.mkdir();prior=OUT.parent/'gate_repeat_001'
    prev=json.loads((prior/'summary.json').read_text());src=OUT.parent/'ceiling_joint_005/best.pt';assert digest(src)==prev['parent']
    rows=next(g['rows'] for g in prev['groups'] if g['w']==.004)
    paths={r['seed']:Path(r['path']) for r in rows};assert all(digest(paths[r['seed']])==r['sha'] for r in rows)
    protocol.m,protocol.h=f.accelerated(1);protocol.m.eval().requires_grad_(False);protocol.h.load_state_dict(load(src)['head']);protocol.h.eval().requires_grad_(False)
    dev=f.devdata()[1];dp=cache(dev);y=data('train',8000);p=cache(y)
    results={k:[] for k in ('control','wide','time')};old=AdaptiveMultiViscous().cuda()
    for seed in paths:
        old.load_state_dict(load(paths[seed]));start=score(old,dp,dev)
        for k in results:results[k].append(fit(seed,k))
    means={k:list(map(st.mean,zip(*(r['dev'] for r in v)))) for k,v in results.items()}
    pick=min(means,key=lambda k:means[k][0]);print(means,pick,flush=True)
    out=dict(rows=results,means=means,selected=pick,src=digest(src),script=digest(Path(__file__)))
    (root/'dev.json').write_text(json.dumps(out,indent=2));del p,y
    t=data('test',1000);tp=cache(t);tests={}
    for k in dict.fromkeys(['old','control',pick]):
        tests[k]=[]
        for row in results[pick if k=='old' else k]:
            s=row['seed'];net=old if k=='old' else Extended(k).cuda();path=paths[s] if k=='old' else root/f'{k}_{s}/best.pt'
            assert digest(path)==row['parent' if k=='old' else 'sha'];net.load_state_dict(load(path));tests[k].append(score(net,tp,t))
    out.update(test=tests,test_mean={k:list(map(st.mean,zip(*v))) for k,v in tests.items()});print(out['test_mean'])
    (root/'summary.json').write_text(json.dumps(out,indent=2))
