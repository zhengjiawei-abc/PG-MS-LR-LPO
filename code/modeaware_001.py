from gate_expand_001 import Extended
import gate_repeat_001 as protocol
from gate_repeat_001 import *
from torch import nn
import torch.nn.functional as F
import statistics as st
class ModeAware(Extended):
    def __init__(self):
        super().__init__('time')
        self.local=nn.Sequential(nn.Linear(5,8),nn.SiLU(),nn.Linear(8,2))
    def forward(self,q):
        v=q.transpose(1,2).contiguous(); u=torch.fft.rfft(v)[...,1:65]
        b=torch.fft.rfft(v.square())[...,1:65]*self.flux
        d=self.decay*(u[:,:-1]+b[:,:-1])+b[:,1:]-u[:,1:]; total=d
        for stride in (1,2,4,8): total=total+F.pad(total[:,:-stride],(0,0,stride,0))*self.decay.pow(stride)
        ic=torch.fft.rfft(q[:,:,0],dim=1)[:,1:9]
        gates=self.conditioner(torch.cat((ic.real,ic.imag),1)).view(-1,4,64).tanh()
        def blend(g):
            a,c,l,r=g.unbind(1); t=self.early
            return (t*a[:,None]+(1-t)*c[:,None])*d+(t*l[:,None]+(1-t)*r[:,None])*(total-d)
        z=blend(self.gates.tanh()[None])+blend(gates)
        feat=torch.stack((u[:,1:].abs().log1p(),(10*d.abs()).log1p(),(10*total.abs()).log1p(),self.decay.expand_as(d.real)),dim=-1)
        mode=torch.linspace(1/64,1,64,device=q.device,dtype=q.dtype).view(1,1,64,1).expand(*feat.shape[:-1],1)
        a,c=self.local(torch.cat((feat,mode),-1)).tanh().unbind(-1); z=z+a*d+c*(total-d)
        change=torch.fft.irfft(F.pad(z,(1,64)),n=256).transpose(1,2)
        return torch.cat((q[:,:,:1],q[:,:,1:]+change),2)
if __name__=='__main__':
    prior=OUT.parent/'gate_continue_003'; root=OUT.parent/'modeaware_001'; root.mkdir(exist_ok=False)
    prev=json.loads((prior/'summary.json').read_text()); src=OUT.parent/'ceiling_joint_005/best.pt'
    protocol.m,protocol.h=f.accelerated(1); protocol.m.eval().requires_grad_(False); protocol.h.load_state_dict(load(src)['head']); protocol.h.eval().requires_grad_(False)
    dev=f.devdata()[1]; dp=cache(dev); y=data('train',8000); p=cache(y); rows=[]; nets={}
    for row in prev['rows']:
        seed=row['seed']; oldpath=prior/f'time_{seed}'/'best.pt'; assert digest(oldpath)==row['sha']
        old=Extended('time').cuda(); old.load_state_dict(load(oldpath)); old.eval()
        net=ModeAware().cuda(); sd=load(oldpath); local_sd={k:v for k,v in sd.items() if not k.startswith('local.')}; net.load_state_dict(local_sd,strict=False)
        with torch.no_grad():
            net.local[0].weight[:,:4].copy_(old.local[0].weight); net.local[0].weight[:,4].zero_(); net.local[0].bias.copy_(old.local[0].bias); net.local[2].load_state_dict(old.local[2].state_dict())
            torch.testing.assert_close(net(dp[:16]),old(dp[:16]),atol=1e-7,rtol=1e-6)
        net.gates.requires_grad_(False); net.conditioner.requires_grad_(False); net.eval(); start=score(net,dp,dev)
        folder=root/f'seed_{seed}';folder.mkdir(); gen=torch.Generator(device='cuda').manual_seed(seed+7000)
        opt=torch.optim.AdamW(net.local.parameters(),lr=.0005,weight_decay=0); limit=2500; sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,limit)
        best=start; beststep=0; stale=0; trace=[]; ck=folder/'best.pt';torch.save(net.state_dict(),ck)
        for n in range(1,limit+1):
            net.train(); idx=torch.randint(8000,(24,),generator=gen,device='cuda');opt.zero_grad(set_to_none=True)
            e,r=metrics(net(p[idx]),y[idx]).mean(0);(.5*(e+.004*r)).backward();torch.nn.utils.clip_grad_norm_(net.local.parameters(),1,error_if_nonfinite=True);opt.step();sch.step()
            if n%50:continue
            v=score(net,dp,dev);trace.append([n,*v]);stale+=1
            if v[0]<best[0]-1e-8 and v[1]<=start[1]:best=v;beststep=n;stale=0;torch.save(net.state_dict(),ck)
            if stale>=12:break
        rec=dict(seed=seed,steps=n,best_step=beststep,plateau=stale>=12,baseline=start,dev=best,sha=digest(ck),parent=digest(oldpath),params_added=8,lr_local=.0005)
        (folder/'train.json').write_text(json.dumps(dict(**rec,trace=trace),indent=2));rows.append(rec);nets[seed]=net;print('DONE',rec,flush=True)
    del p,y
    test=data('test',1000);tp=cache(test); tests={}; baseline={}
    for row in rows:
        s=row['seed']; model=nets[s];model.load_state_dict(load(root/f'seed_{s}'/'best.pt'));tests[str(s)]=score(model,tp,test)
        old=Extended('time').cuda();old.load_state_dict(load(prior/f'time_{s}'/'best.pt'));baseline[str(s)]=score(old,tp,test)
    result=dict(rows=rows,dev_mean=[st.mean(r['dev'][i] for r in rows) for i in range(2)],test=tests,baseline_test=baseline,parent_summary=digest(prior/'summary.json'),script=digest(Path(__file__)))
    (root/'summary.json').write_text(json.dumps(result,indent=2));print('SUMMARY',result,flush=True)
