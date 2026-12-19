"""Dev-only matched residual heads on frozen two-expert Burgers predictions."""
import argparse, hashlib, json, math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from burgers_common import NU, count_parameters
from coord_attention_operator import CoordAttentionOperator, OperatorConfig
from finetune_multiviscosity_burgers import DATA_001, DATA_01_FULL, load_cache, gather_fields
from adaptive_physics_burgers import normalized_residual_map

ROOT = Path(__file__).resolve().parents[1] / 'experiments/burgers_multiviscosity'
SOURCE = ROOT / 'refiner_h32x2k7_s1_2k/model.pt'
K = math.pi / 2

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Conv2d(7, 6, 3)
        self.b = nn.Conv2d(6, 1, 3)
        nn.init.zeros_(self.b.weight)
        nn.init.zeros_(self.b.bias)

    def forward(self, c, z, t):
        def pad(x):
            return F.pad(F.pad(x, (1,1,0,0), 'replicate'), (0,0,1,1), 'circular')
        x = torch.cat([c, z[:,None], t.expand_as(z)[:,None]], 1)
        y = self.b(pad(F.silu(self.a(pad(x)))))[:,0]
        return F.pad(y[:,:,1:], (1,0))


def condition(p, i):
    scale = p.square().mean((1,2),keepdim=True).sqrt().clamp_min(1e-6)
    time = torch.linspace(0,1,p.size(2),device=p.device).expand_as(p)
    dx = (p.roll(-1,1)-p.roll(1,1))/scale
    dt = F.pad(p.diff(dim=2),(1,0))/scale
    return torch.stack([p/scale,time,torch.full_like(p,float(i)),dx,dt],1), .02*scale


def correct(head, p, i, mode):
    if head is None:
        return p
    c, scale = condition(p,i)
    z = torch.zeros_like(p)
    if mode == 'direct':
        return p + scale*head(c,z,z)
    # Deterministic two-step Euler from the Gaussian mean, not posterior sampling.
    for t in (0., .5):
        z = z + .5*K*head(c,z,z.new_tensor(t))
    return p + scale*z


@torch.no_grad()
def cache(model, n, seed):
    data = {}
    for i,nu in enumerate((NU,.1)):
        for split, size in [('dev',1000),('train',n)]:
            path = DATA_01_FULL / f'{split}.cache.npy' if i else DATA_001 / ('burgers_nu0.01_'+('train_000' if split=='train' else split)+'.cache.npy')
            N = 1000 if split=='dev' else 8000
            arr = load_cache(path,N)
            ids = torch.arange(N) if split=='dev' else torch.randperm(N,generator=torch.Generator().manual_seed(seed))[:size].sort().values
            pair = torch.empty(2,size,256,101,device='cuda')
            for j,idx in enumerate(ids.split(64)):
                y = gather_fields(arr,idx).cuda()[...,0]
                p = model.forward_grid(y[:,:,0],viscosity=y.new_full((len(y),),nu))
                pair[:,64*j:64*j+len(y)] = torch.stack([p,y])
            data[split,i] = pair
            print('cached',i,split,size,flush=True)
    return data


@torch.no_grad()
def evaluate(data, head=None, mode='base'):
    metrics = []
    for i,nu in enumerate((NU,.1)):
        chunks = []
        for p,y in data['dev',i].split(64,dim=1):
            q = correct(head,p,i,mode)
            err = (q-y).flatten(1).norm(dim=1)/y.flatten(1).norm(dim=1).clamp_min(1e-8)
            r = normalized_residual_map(q,nu)[0].mean((1,2))
            chunks.append(torch.stack([err,r],1))
        l,r = torch.cat(chunks).mean(0).tolist()
        metrics.append([l,math.sqrt(r)])
    return dict(by_nu=metrics,l2=sum(x[0] for x in metrics)/2,pde=sum(x[1] for x in metrics)/2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name',required=True)
    ap.add_argument('--seed',type=int,default=281)
    ap.add_argument('--steps',type=int,default=400)
    ap.add_argument('--samples',type=int,default=1024)
    args = ap.parse_args()
    out = ROOT / args.name
    out.mkdir(exist_ok=False)
    sha = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    ck = torch.load(SOURCE,map_location='cpu',weights_only=False)
    model = CoordAttentionOperator(OperatorConfig(**ck['operator'])).cuda().eval().requires_grad_(False)
    model.load_state_dict(ck["state_dict"], strict=True)
    data = cache(model,args.samples,args.seed)
    base = evaluate(data)
    assert abs(base["l2"] - .017318) < .00005, base
    report = dict(source=str(SOURCE.relative_to(ROOT)),sha256=sha,args=vars(args),base=base,params=count_parameters(model)+count_parameters(Head()))
    print(report,flush=True)
    for mode in ('direct','flow','hybrid','anchored'):
        torch.manual_seed(args.seed)
        head = Head().cuda()
        opt = torch.optim.AdamW(head.parameters(),lr=.002)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.steps)
        gen = torch.Generator(device='cuda').manual_seed(args.seed)
        best, stale = float('inf'),0
        report[mode] = []
        for step in range(1,args.steps+1):
            opt.zero_grad()
            for i in range(2):
                ids = torch.randint(args.samples,(16,),device='cuda',generator=gen)
                p,y = data['train',i].index_select(1,ids)
                c,s = condition(p,i)
                target = (y-p)/s
                if mode == 'direct':
                    loss = (head(c,torch.zeros_like(p),p.new_zeros(()))-target).square().mean()
                else:
                    t = torch.rand(len(p),1,1,device='cuda')
                    a,b = (K*t).sin(),(K*t).cos()
                    eps = torch.randn_like(p)
                    eps[:,:,0] = 0
                    z = a*target+b*eps
                    v = head(c,z,t)
                    loss = (v-(b*target-a*eps)).square().mean()
                    if mode in ('hybrid','anchored'):
                        # Separate noise prediction via shared head with negative time tag.
                        noise_pred = head(c,z,-1-t)
                        loss = loss + .25*(noise_pred-eps).square().mean()
                    if mode == 'anchored':
                        # Supervise actual deterministic solver endpoint too.
                        loss = loss + 4*((correct(head,p,i,mode)-y)/s).square().mean()
                (.5*loss).backward()
            opt.step()
            sched.step()
            if step%50 and step!=args.steps:
                continue
            row = dict(step=step,**evaluate(data,head,mode))
            print(mode,row,flush=True)
            report[mode].append(row)
            if not math.isfinite(row['l2']+row['pde']):
                raise ValueError(row)
            if row['l2'] < best:
                best,stale = row['l2'],0
                torch.save(dict(head=head.state_dict(),mode=mode,source_sha256=sha,dev=row),out/(mode+'.pt'))
            else:
                stale += 1
            (out/'dev.json').write_text(json.dumps(report,indent=2))
            if stale >= 3:
                break

if __name__ == '__main__':
    main()


