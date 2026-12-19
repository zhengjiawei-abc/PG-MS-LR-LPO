from modeaware_001 import ModeAware
import gate_repeat_001 as protocol
from gate_repeat_001 import *
import statistics as st
if __name__=='__main__':
    prior=OUT.parent/'modeaware_001'; root=OUT.parent/'modeaware_002'; root.mkdir(exist_ok=False)
    prev=json.loads((prior/'summary.json').read_text()); src=OUT.parent/'ceiling_joint_005/best.pt'
    protocol.m,protocol.h=f.accelerated(1);protocol.m.eval().requires_grad_(False);protocol.h.load_state_dict(load(src)['head']);protocol.h.eval().requires_grad_(False)
    dev=f.devdata()[1];dp=cache(dev);y=data('train',8000);p=cache(y);rows=[];models={}
    for row in prev['rows']:
        if row['seed']==294: continue
        s=row['seed'];path=prior/f'seed_{s}'/'best.pt';assert digest(path)==row['sha']
        net=ModeAware().cuda();net.load_state_dict(load(path));net.gates.requires_grad_(False);net.conditioner.requires_grad_(False);net.eval();start=score(net,dp,dev);assert all(abs(a-b)<1e-7 for a,b in zip(start,row['dev']))
        models[s]=net;folder=root/f'seed_{s}';folder.mkdir();gen=torch.Generator(device='cuda').manual_seed(s+8000)
        opt=torch.optim.AdamW(net.local.parameters(),lr=.00015,weight_decay=0);limit=4000;sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,limit)
        best=start;beststep=0;stale=0;trace=[];ck=folder/'best.pt';torch.save(net.state_dict(),ck)
        for n in range(1,limit+1):
            net.train();idx=torch.randint(8000,(24,),generator=gen,device='cuda');opt.zero_grad(set_to_none=True);e,r=metrics(net(p[idx]),y[idx]).mean(0);(.5*(e+.004*r)).backward();torch.nn.utils.clip_grad_norm_(net.local.parameters(),1,error_if_nonfinite=True);opt.step();sch.step()
            if n%50:continue
            v=score(net,dp,dev);trace.append([n,*v]);stale+=1
            if v[0]<best[0]-1e-8 and v[1]<=start[1]:best=v;beststep=n;stale=0;torch.save(net.state_dict(),ck)
            if stale>=12:break
        rec=dict(seed=s,steps=n,best_step=beststep,plateau=stale>=12,patience_validations=12,baseline=start,dev=best,sha=digest(ck),parent=digest(path),lr_local=.00015)
        (folder/'train.json').write_text(json.dumps(dict(**rec,trace=trace),indent=2));rows.append(rec);print('DONE',rec,flush=True)
    del p,y
    result=dict(rows=rows,dev_mean=[st.mean(r['dev'][i] for r in rows) for i in range(2)],parent_summary=digest(prior/'summary.json'),script=digest(Path(__file__)))
    (root/'summary.json').write_text(json.dumps(result,indent=2));print('SUMMARY',result,flush=True)
