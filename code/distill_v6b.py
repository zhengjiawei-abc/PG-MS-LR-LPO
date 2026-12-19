"""High-viscosity PG student. Teacher is imported only for training."""
import torch,json,math
from guided_full_burgers import ROOT,SOURCE,digest,PHYS,NU,CoordAttentionOperator,OperatorConfig,features,endpoint,Guided,normalized_residual_map,count_parameters
from finetune_multiviscosity_burgers import DATA_01_FULL,DATA_001,load_cache,gather_fields
from conditional_fno_burgers import ConditionalFNO1d

OUT=ROOT/'distill_v6b_281'
PARENT=ROOT/'guided_full_v2_281/pde_flow.pt'

def student():
    ck=torch.load(SOURCE,map_location='cpu',weights_only=False)
    m=CoordAttentionOperator(OperatorConfig(**ck['operator']))
    m.load_state_dict(ck['state_dict'])
    src=torch.load(ROOT/'fm_vp_h6_281/direct.pt',map_location='cpu',weights_only=True)
    head=Guided(src['head'],True)
    old=torch.load(PARENT,map_location='cpu',weights_only=True)
    assert old['source_sha']==digest(SOURCE)
    head.load_state_dict(old['head'])
    return m.cuda().eval().requires_grad_(False),head.cuda().eval().requires_grad_(False)


def forward(m,h,x,i):
    tags=x.new_full((len(x),),(NU,.1)[i])
    if h is None:return m(x,tags)
    p=m.forward_grid(x,viscosity=tags)
    c,s=features(p,i,True)
    field=p+s*endpoint(h,c,True)
    if i==1:
        field=field+(x.mean(1)[:,None,None]-field.mean(1,keepdim=True))
        field=torch.cat([x[:,:,None],field[:,:,1:]],2)
    return field

@torch.no_grad()
def score(m,h,data,i):
    parts=[]
    for y in data.split(64):
        q=forward(m,h,y[:,:,0],i)
        if h is not None:assert torch.equal(q[:,:,0],y[:,:,0])
        e=q-y
        rel=e.flatten(1).norm(dim=1)/y.flatten(1).norm(dim=1).clamp_min(1e-8)
        r=normalized_residual_map(q,PHYS[i])[0].mean((1,2))
        parts.append(torch.stack([rel,r,e.mean(1).square().mean(1),e.square().mean((1,2))],1))
    a=torch.cat(parts)
    return dict(l2=a[:,0].mean().item(),pde=a[:,1].mean().sqrt().item(),mean_error_share=(a[:,2].sum()/a[:,3].sum()).item())

def data(path,n):
    a=load_cache(path,n)
    return torch.cat([gather_fields(a,idx).cuda()[...,0] for idx in torch.arange(n).split(128)])

def main():
    OUT.mkdir(exist_ok=False)
    y=data(DATA_01_FULL/'train.cache.npy',8000)
    dev=data(DATA_01_FULL/'dev.cache.npy',1000)
    low=data(DATA_001/'burgers_nu0.01_dev.cache.npy',1000)
    m,h=student()
    base=score(m,h,dev,1);base_low=score(m,h,low,0)
    print('base',base,base_low,flush=True)
    assert base['l2']<.02
    log=dict(source=digest(SOURCE),parent=digest(PARENT),base=base,low=base_low,params=count_parameters(m)+count_parameters(h),runs={})
    del m,h
    from burgers_hybrid_v5 import cole_hopf
    teacher=torch.cat([cole_hopf(b[:,:,0]) for b in y.split(64)])
    assert torch.isfinite(teacher).all()
    print('teacher train ready',teacher.shape,flush=True)
    for mode,alpha in [('control',0.),('distill',.5)]:
        m,h=student()
        cond=[p for k,p in m.named_parameters() if k.endswith(('viscosity_film.weight','viscosity_gain.weight','viscosity_embedding.weight'))]
        expert=list(m.grid_output_physics_refiner_experts[1].parameters())
        assert cond
        for p in cond+expert:p.requires_grad_(True)
        opt=torch.optim.AdamW([dict(params=cond,lr=3e-7),dict(params=expert,lr=3e-7)],weight_decay=0)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,250)
        order=torch.randperm(8000,generator=torch.Generator().manual_seed(1601)).cuda().view(250,32)
        rows=[];best=base['l2'];stale=0
        log['runs'][mode]=dict(alpha=alpha,rows=rows,trainable=sum(p.numel() for p in cond+expert))
        for step,ids in enumerate(order,1):
            target=y.index_select(0,ids)
            pred=forward(m,h,target[:,:,0],1)
            scale=target.square().mean((1,2)).clamp_min(1e-8)
            def loss(t):return ((pred-t).square().mean((1,2))/scale).mean()
            fit=loss(target)
            if alpha:fit=(1-alpha)*fit+alpha*loss(teacher.index_select(0,ids))
            phys=normalized_residual_map(pred,PHYS[1])[0].mean()
            opt.zero_grad();(fit+4e-6*phys).backward();opt.step();sch.step()
            if step%50:continue
            row=dict(step=step,**score(m,h,dev,1));rows.append(row)
            print(mode,row,flush=True)
            assert math.isfinite(row['l2']+row['pde'])
            if row['l2']<best:
                best,stale=row['l2'],0
                torch.save(dict(operator=vars(m.cfg),state_dict=m.state_dict(),head=h.state_dict(),dev=row,mode=mode),OUT/(mode+'.pt'))
            else:stale+=1
            (OUT/'dev.json').write_text(json.dumps(log,indent=2))
            if stale>=2:break
    del teacher,m,h
    for mode in log['runs']:
        m,h=student(); path=OUT/(mode+'.pt')
        if path.exists():
            ck=torch.load(path,map_location='cpu',weights_only=False)
            m.load_state_dict(ck['state_dict']);h.load_state_dict(ck['head'])
        result=dict(high=score(m,h,dev,1),low=score(m,h,low,0))
        assert abs(result['low']['l2']-base_low['l2'])<1e-6
        print(mode,'replay',result,flush=True);log['runs'][mode]['replay']=result
    log['fno']=[]
    for seed in (7,11,23):
        ck=torch.load(ROOT/f'conditional_fno_s{seed}_24k/model.pt',map_location='cpu',weights_only=False)
        cfg=ck['config'];f=ConditionalFNO1d(cfg['modes'],cfg['width'],cfg['layers'],101).cuda().eval()
        f.load_state_dict(ck['state_dict']);log['fno'].append(score(f,None,dev,1))
    print('FNO',log['fno'],flush=True)
    (OUT/'dev.json').write_text(json.dumps(log,indent=2))

if __name__=='__main__':main()
