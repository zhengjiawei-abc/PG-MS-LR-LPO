"""V10: compact inference heads for V9. Train on cached training predictions only."""
import torch,json,math,statistics
from torch import nn
from torch.nn import functional as F
from balanced_v9 import balanced
from decoder_v9 import SOURCE,DEST,digest,data,DATA_01_FULL,DATA_001,FastExpert
from guided_full_burgers import features,endpoint,NU,PHYS,normalized_residual_map,count_parameters
from finetune_multiviscosity_burgers import load_cache,gather_fields
OUT=DEST.parent/'compact_v10_281'

class Single(nn.Module):
    def __init__(self,h):
        super().__init__()
        self.a=nn.Conv2d(6,6,3,device='cuda'); self.b=nn.Conv2d(6,1,3,device='cuda')
        with torch.no_grad():
            self.a.weight.copy_(h.a.weight[:,[0,1,2,3,4,7]])
            self.a.bias.copy_(h.a.bias+.25*h.a.weight[:,6].sum((1,2)))
            self.b.load_state_dict(h.b.state_dict())
    def forward(self,c):
        def pad(x):return F.pad(F.pad(x,(1,1,0,0),'replicate'),(0,0,1,1),'circular')
        out=self.b(pad(F.silu(self.a(pad(c)))))[:,0]
        return F.pad(out[:,:,1:],(1,0))

@torch.no_grad()
def compact(layer,x,width):
    # Greedy channel selection + least-squares mixing, absorbed into 7x7 filter.
    layer=layer.layer
    a=F.silu(layer[0](x.half())).float().permute(0,2,3,1).reshape(-1,32)[::13].double()
    gram=a.T@a;res=gram.clone();ids=[]
    for _ in range(width):
        idx=int((res.square().sum(0)/res.diag().clamp_min(1e-10)).argmax())
        ids.append(idx);v=res[:,idx];res=res-v[:,None]*v[None,:]/res[idx,idx].clamp_min(1e-10)
    mix=torch.linalg.solve(gram[ids][:,ids]+1e-8*torch.eye(width,device='cuda'),gram[ids])
    net=nn.Sequential(nn.Conv2d(3,width,1),nn.SiLU(),nn.Conv2d(width,1,7,padding=3)).cuda()
    net[0].weight.copy_(layer[0].weight[ids]);net[0].bias.copy_(layer[0].bias[ids])
    net[2].weight.copy_(torch.einsum('ij,ojxy->oixy',mix.float(),layer[2].weight.float()));net[2].bias.copy_(layer[2].bias)
    return FastExpert(net)

def prediction(m,h,x,i):
    p=m.forward_grid(x,viscosity=x.new_full((len(x),),(NU,.1)[i]))
    c,s=features(p,i,True)
    q=p+s*(h(c) if isinstance(h,Single) else endpoint(h,c,True))
    if i:q=torch.cat([x[:,:,None],(q+(x.mean(1)[:,None,None]-q.mean(1,keepdim=True)))[:,:,1:]],2)
    return q

@torch.no_grad()
def prepare(m,h):
    cache=[];experts=[]
    for i,filename in enumerate((DATA_001/'burgers_nu0.01_train_000.cache.npy',DATA_01_FULL/'train.cache.npy')):
        arr=load_cache(filename,8000);ids=torch.randperm(8000,generator=torch.Generator().manual_seed(1819))[:1024].sort().values
        layer=m.grid_output_physics_refiner_experts[i];inputs=[]
        hook=layer.register_forward_pre_hook(lambda module,args:inputs.append(args[0][:16].clone()))
        batches=[]
        for j,index in enumerate(ids.split(64)):
            y=gather_fields(arr,index).cuda()[...,0]
            p=m.forward_grid(y[:,:,0],viscosity=y.new_full((len(y),),(NU,.1)[i]))
            if j==0:hook.remove()
            c,s=features(p,i,True);t=endpoint(h,c,True)
            batches.append(torch.stack([p,y,t],1))
        experts.append(compact(layer,inputs[0],8));cache.append(torch.cat(batches))
        print('cached',i,flush=True)
    return cache,experts

@torch.no_grad()
def validate(m,h,dev):
    rows=[]
    for i,ys in enumerate(dev):
        chunks=[]
        for y in ys.split(64):
            q=prediction(m,h,y[:,:,0],i);assert torch.equal(q[:,:,0],y[:,:,0])
            e=(q-y).flatten(1).norm(dim=1)/y.flatten(1).norm(dim=1).clamp_min(1e-8)
            r=normalized_residual_map(q,PHYS[i])[0].mean((1,2))
            chunks.append(torch.stack([e,r],1))
        l,r=torch.cat(chunks).mean(0).tolist();rows.append([l,math.sqrt(r)])
    return dict(by_nu=rows,l2=sum(x[0] for x in rows)/2,pde=sum(x[1] for x in rows)/2,params=count_parameters(m)+count_parameters(h))

def devdata():return [data(DATA_001/'burgers_nu0.01_dev.cache.npy',1000),data(DATA_01_FULL/'dev.cache.npy',1000)]

def main():
    OUT.mkdir(exist_ok=False);torch.manual_seed(1819)
    m,h=balanced();dev=devdata();base=validate(m,h,dev);print('baseline',base,flush=True)
    cache,experts=prepare(m,h)
    torch.save([e.state_dict() for e in experts],OUT/'experts.pt')
    net=Single(h);opt=torch.optim.AdamW(net.parameters(),lr=.0005);sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,400)
    rows=[];best=float('inf');stale=0
    for step in range(401):
        if step:
            opt.zero_grad()
            for i in range(2):
                p,y,t=cache[i].index_select(0,torch.randint(1024,(16,),device='cuda')).unbind(1)
                c,s=features(p,i,True);v=net(c)
                loss=.8*(v-t).square().mean()+.2*(v-(y-p)/s).square().mean()
                (.5*loss).backward()
            opt.step();sched.step()
        if step%100:continue
        row=dict(step=step,**validate(m,net,dev));rows.append(row);print('single',row,flush=True)
        if row['l2']<best:
            best,stale=row['l2'],0;torch.save(net.state_dict(),OUT/'single.pt')
        else:stale+=1
        (OUT/'train.json').write_text(json.dumps(dict(source=digest(SOURCE),base=base,rows=rows),indent=2))
        if stale>=2:break

if __name__=='__main__':main()
