"""V10 inference for homogeneous PDEBench batches; width=24 is the balanced variant."""
from check_compact_v10 import build
from compact_v10 import OUT,FastExpert,nn,torch,prediction,digest,SOURCE,json

def load_v10(width=24):
    if width not in (8,16,24,32):raise ValueError(width)
    assert digest(SOURCE)==json.loads((OUT/'train.json').read_text())['source']
    m,h=build('both' if width==8 else 'single')
    if width in (16,24):
        layers=nn.ModuleList([FastExpert(nn.Sequential(nn.Conv2d(3,width,1),nn.SiLU(),nn.Conv2d(width,1,7,padding=3)).cuda()) for _ in range(2)])
        layers.load_state_dict(torch.load(OUT/f'experts{width}.pt',map_location='cpu',weights_only=True))
        m.grid_output_physics_refiner_experts=layers.eval()
    return m,h

@torch.inference_mode()
def infer(pair,x,label):
    if label not in (.01,.1):raise ValueError('expected scalar PDEBench label 0.01 or 0.1')
    return prediction(*pair,x,int(label==.1))

if __name__=='__main__':
    from compact_v10 import devdata,validate
    m,h=load_v10();dev=devdata();r=validate(m,h,dev)
    assert abs(r['l2']-json.loads((OUT/'widths.json').read_text())['24']['l2'])<1e-6
    for y,label in zip(dev,(.01,.1)):
        x=y[:8,:,0];q=infer((m,h),x,label);assert torch.isfinite(q).all() and torch.equal(q[:,:,0],x)
    print(r)
