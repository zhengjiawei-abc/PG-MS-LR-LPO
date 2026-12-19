"""Full-grid Burgers: tune only the one-step physical correction; dev-only."""
import json, torch, statistics, argparse
from torch import nn
from pathlib import Path
import fast_v11 as f
from compact_v10 import OUT, SOURCE, digest, DATA_001, load_cache, gather_fields
from guided_full_burgers import features, PHYS, normalized_residual_map

def evaluate(pair,dev,high=None):
    m,h=pair
    rows=[]
    for i,y in enumerate(dev):
        m.group=i
        rows.append(f.check(lambda x:f.prediction(m,high if i and high is not None else h,x,i),y,i))
    return dict(by_label=rows,l2=statistics.mean(r[0] for r in rows),
                pde=statistics.mean(r[1] for r in rows))

@torch.no_grad()
def cache(m,i,path):
    arr=load_cache(path,8000)
    ids=torch.randperm(8000,generator=torch.Generator().manual_seed(291))[:2048].sort().values
    m.group=i
    ys=[];ps=[]
    for idx in ids.split(32):
        y=gather_fields(arr,idx).cuda()[...,0]
        p=m.forward_grid(y[:,:,0],viscosity=y.new_full((len(y),),(f.NU,.1)[i]))
        ys.append(y);ps.append(p)
    return torch.cat(ys),torch.cat(ps)

def correct(h,p,x,i):
    c,s=features(p,i,True)
    q=p+s*h(c)
    if i:q=torch.cat([x[:,:,None],(q+(x.mean(1)[:,None,None]-q.mean(1,keepdim=True)))[:,:,1:]],2)
    return q

def train(folder,dev,lr):
    m,h=f.accelerated(0)
    baseline=evaluate((m,h),dev)
    raw,head=f.load_v10()
    report=dict(lr=lr,baseline=baseline,params=f.count_parameters(raw)+f.count_parameters(head),
                routed_params=f.count_parameters(raw)+2*f.count_parameters(head),updated=f.count_parameters(h),rows=[],best_step=0,
                hashes={p.name:digest(p) for p in (SOURCE,OUT/'single.pt',OUT/'experts24.pt')})
    print(report,flush=True)
    assert abs(baseline['l2']-.016038916)<1e-6
    del raw,head
    data=[cache(m,i,path) for i,path in enumerate((DATA_001/'burgers_nu0.01_train_000.cache.npy',))]
    for i,(y,p) in enumerate(data):
        m.group=i
        x=y[:32,:,0]
        torch.testing.assert_close(correct(h,p[:32],x,i),f.prediction(m,h,x,i),atol=1e-6,rtol=1e-5)
    high=f.load_v10()[1].requires_grad_(False); h.requires_grad_(True)
    opt=torch.optim.AdamW(h.parameters(),lr=lr,weight_decay=0)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,500)
    gen=torch.Generator(device='cuda').manual_seed(291)
    best=baseline;stale=0
    torch.save(h.state_dict(),folder/'head.pt')
    for step in range(1,501):
        opt.zero_grad()
        for i,(y,p) in enumerate(data):
            idx=torch.randint(len(y),(24,),device='cuda',generator=gen)
            t=y[idx];q=correct(h,p[idx],t[:,:,0],i)
            rel=(q-t).flatten(1).norm(dim=1)/t.flatten(1).norm(dim=1).clamp_min(1e-8)
            phys=normalized_residual_map(q,PHYS[i])[0].mean()
            (.5*(rel.mean()+.003*phys)).backward()
        nn.utils.clip_grad_norm_(h.parameters(),1.,error_if_nonfinite=True)
        opt.step();sched.step()
        if step%100:continue
        row=dict(step=step,**evaluate((m,h),dev,high))
        report['rows'].append(row);print(row,flush=True)
        if row['l2']<best['l2'] and row['pde']<=baseline['pde'] and all(a[0]<=b[0] for a,b in zip(row['by_label'],baseline['by_label'])):
            best=row;stale=0;report['best_step']=step
            torch.save(h.state_dict(),folder/'head.pt')
        else:stale+=1
        (folder/'train.json').write_text(json.dumps(report,indent=2))
        if stale>=2 or row['l2']>baseline['l2']+.0002:break
    return best

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--lr",type=float,default=1e-4)
    args=parser.parse_args()
    folder=args.folder
    folder.mkdir(exist_ok=False)
    train(folder,f.devdata(),args.lr)


