from gate_expand_001 import Extended
import gate_repeat_001 as protocol
from gate_repeat_001 import *
import statistics as st
if __name__ == '__main__':
    prior=OUT.parent/'gate_continue_003'; root=OUT.parent/'gate_continue_004'; root.mkdir(exist_ok=False)
    prev=json.loads((prior/'summary.json').read_text()); row=next(x for x in prev['rows'] if x['seed']==292)
    src=OUT.parent/'ceiling_joint_005/best.pt'; protocol.m,protocol.h=f.accelerated(1); protocol.m.eval().requires_grad_(False); protocol.h.load_state_dict(load(src)['head']); protocol.h.eval().requires_grad_(False)
    dev=f.devdata()[1]; dp=cache(dev); y=data('train',8000); p=cache(y)
    seed=292; path=prior/'time_292'/'best.pt'; assert digest(path)==row['sha']
    net=Extended('time').cuda(); net.load_state_dict(load(path)); net.gates.requires_grad_(False); net.eval(); start=score(net,dp,dev); assert all(abs(a-b)<1e-7 for a,b in zip(start,row['dev']))
    folder=root/'time_292'; folder.mkdir(); gen=torch.Generator(device='cuda').manual_seed(seed+5000)
    opt=torch.optim.AdamW([{'params':net.conditioner.parameters(),'lr':1e-7},{'params':net.local.parameters(),'lr':2e-5}],weight_decay=0)
    limit=5000; sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,limit); best=start; beststep=0; stale=0; trace=[]; outpath=folder/'best.pt'; torch.save(net.state_dict(),outpath)
    for n in range(1,limit+1):
        net.train(); idx=torch.randint(8000,(24,),generator=gen,device='cuda'); opt.zero_grad(set_to_none=True)
        e,r=metrics(net(p[idx]),y[idx]).mean(0); (.5*(e+.004*r)).backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True); opt.step(); sch.step()
        if n%50: continue
        v=score(net,dp,dev); trace.append([n,*v]); stale+=1
        if v[0]<best[0]-1e-8 and v[1]<=start[1]: best=v; beststep=n; stale=0; torch.save(net.state_dict(),outpath)
        if stale>=12: break
    del p,y
    test=data('test',1000); tp=cache(test); final=Extended('time').cuda(); final.load_state_dict(load(outpath)); tv=score(final,tp,test)
    result=dict(seed=seed,steps=n,best_step=beststep,plateau=stale>=12,patience_validations=12,baseline=start,dev=best,test=tv,sha=digest(outpath),parent=digest(path),script=digest(Path(__file__)))
    (folder/'train.json').write_text(json.dumps(dict(**result,trace=trace),indent=2)); (root/'summary.json').write_text(json.dumps(result,indent=2)); print(result,flush=True)
