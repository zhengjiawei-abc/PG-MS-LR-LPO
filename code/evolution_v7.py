"""Paired high-viscosity PG dynamics ablations. No test access."""
import torch, json, math
from distill_v6b import student,forward,data,score,DATA_01_FULL,DATA_001,ROOT,PHYS,digest,OUT as PREV

OUT=ROOT/'evolution_v7_281'
START=PREV/'control.pt'
MODES=('control','spectrum','time','dissipation','latent','joint')

def load(path):
    m,h=student()
    ck=torch.load(path,map_location='cpu',weights_only=False)
    m.load_state_dict(ck['state_dict']);h.load_state_dict(ck['head'])
    return m,h

def energy_defect(q):
    # Integrated loss of fluctuation energy per time interval vs trapezoid dissipation.
    e=.5*(q-q.mean(1,keepdim=True)).square().mean(1)
    dx=(q.roll(-1,1)-q.roll(1,1))*128
    d=PHYS[1]*dx.square().mean(1)
    return e.diff(dim=1)+.01*(d[:,1:]+d[:,:-1])

def rel2(x,y):
    return ((x-y).flatten(1).square().mean(1)/y.flatten(1).square().mean(1).clamp_min(1e-8)).mean()

def energy_spectrum(q):
    return torch.fft.rfft(q,dim=1,norm='forward')[:,1:,:].abs().square()

def auxiliaries(mode,q,t,m,states):
    losses=[]
    if mode in ('spectrum','joint'):
        losses.append(rel2(energy_spectrum(q),energy_spectrum(t)))
    if mode in ('time','joint'):
        losses.append(rel2(q.diff(dim=2)/.02,t.diff(dim=2)/.02))
    if mode in ('dissipation','joint'):
        scale=q.detach().var(dim=1,unbiased=False)[:,0].clamp_min(1e-5)
        losses.append((energy_defect(q)/scale[:,None]).square().mean())
    if mode in ('latent','joint'):
        z=states[0];b,channels,length,k=z.shape
        with torch.no_grad():
            # Teacher samples at 0.02 and latent steps at 0.25: interpolate, do not round.
            idx=torch.linspace(0,t.size(2)-1,k,device=t.device)
            lo=idx.floor().long();hi=idx.ceil().long()
            u=torch.lerp(t[:,:,lo],t[:,:,hi],idx-lo)
            encoded=m.dynamics.encoder(u.transpose(1,2).reshape(b*k,-1))
            ref=encoded.view(b,k,channels,length).permute(0,2,3,1)
        losses.append(rel2(z.diff(dim=-1),ref.diff(dim=-1)))
    return losses

@torch.no_grad()
def metrics(m,h,dev):
    vals=[]
    for y in dev.split(64):
        q=forward(m,h,y[:,:,0],1)
        assert torch.equal(q[:,:,0],y[:,:,0])
        from guided_full_burgers import normalized_residual_map
        l=(q-y).flatten(1).norm(dim=1)/y.flatten(1).norm(dim=1).clamp_min(1e-8)
        r=normalized_residual_map(q,PHYS[1])[0].mean((1,2))
        e=energy_defect(q).square().mean(1)
        dt=(q-y).diff(dim=2).square().mean((1,2))/.02**2
        sp=(energy_spectrum(q)-energy_spectrum(y)).square().mean((1,2))
        vals.append(torch.stack([l,r,e,dt,sp],1))
    a=torch.cat(vals).mean(0);a[1:]=a[1:].sqrt()
    return dict(zip(('l2','pde','energy_rms','dt_rmse','spectrum_rmse'),a.tolist()))

def main():
    OUT.mkdir(exist_ok=False)
    dev=data(DATA_01_FULL/'dev.cache.npy',1000)
    y=data(DATA_01_FULL/'train.cache.npy',8000)
    m,h=load(START);base=metrics(m,h,dev)
    assert abs(base['l2']-.01433224)<1e-6
    print('base',base,flush=True)
    from burgers_hybrid_v5 import cole_hopf
    teacher=torch.cat([cole_hopf(b[:,:,0]) for b in y.split(64)])
    assert torch.isfinite(teacher).all()
    log=dict(source=digest(START),base=base,runs={})
    order=torch.randperm(8000,generator=torch.Generator().manual_seed(1729)).cuda().view(250,32)
    for mode in MODES:
        m,h=load(START)
        cond=[p for k,p in m.named_parameters() if k.endswith(('viscosity_film.weight','viscosity_gain.weight','viscosity_embedding.weight'))]
        expert=list(m.grid_output_physics_refiner_experts[1].parameters())
        for p in cond+expert:p.requires_grad_(True)
        opt=torch.optim.AdamW(cond+expert,lr=1e-7,weight_decay=0)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,250)
        states=[]
        def capture(mod,args):
            if torch.is_grad_enabled():states.append(args[0])
        hook=m.grid_decoder.register_forward_pre_hook(capture)
        best=base['l2'];stale=0;rows=[]
        log['runs'][mode]=dict(rows=rows,trainable=sum(p.numel() for p in cond+expert))
        for step,ids in enumerate(order,1):
            states.clear();target=y.index_select(0,ids)
            q=forward(m,h,target[:,:,0],1)
            fit=rel2(q,target)
            from guided_full_burgers import normalized_residual_map
            phys=normalized_residual_map(q,PHYS[1])[0].mean()
            aux=auxiliaries(mode,q,teacher.index_select(0,ids),m,states)
            if step==1:
                def norm(loss):
                    gs=torch.autograd.grad(loss,cond+expert,retain_graph=True,allow_unused=True)
                    return sum(g.square().sum() for g in gs if g is not None).sqrt().item()
                g=norm(fit)
                weights=[.25*g/(len(aux)*max(norm(a),1e-10)) for a in aux]
                log['runs'][mode]['coefficients']=weights
                print(mode,weights,flush=True)
            loss=fit+4e-6*phys+sum(w*a for w,a in zip(weights,aux))
            opt.zero_grad();loss.backward();opt.step();sched.step()
            if step%50:continue
            row=dict(step=step,**metrics(m,h,dev));rows.append(row)
            assert all(math.isfinite(x) for x in row.values())
            print(mode,step,row['l2'],row['pde'],flush=True)
            if row['l2']<best:
                best,stale=row['l2'],0
                torch.save(dict(operator=vars(m.cfg),state_dict=m.state_dict(),head=h.state_dict(),dev=row,mode=mode),OUT/(mode+'.pt'))
            else:stale+=1
            (OUT/'dev.json').write_text(json.dumps(log,indent=2))
            if stale>=2:break
        hook.remove()
    assert digest(START)==log['source']

if __name__=='__main__':main()
