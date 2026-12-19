"""High-viscosity Burgers: gated integrating-factor consistency across adjacent frames."""
import torch
from torch import nn
from burgers_common import NX,NT,T_FINAL,X_LENGTH
from guided_full_burgers import PHYS

class ViscousReadout(nn.Module):
    def __init__(self):
        super().__init__()
        k=2*torch.pi*torch.arange(1,65)/X_LENGTH
        dt=T_FINAL/(NT-1)
        self.register_buffer('decay',torch.exp(-PHYS[1]*dt*k.square()))
        self.register_buffer('flux',-.25j*dt*k)
        self.register_buffer('early',torch.exp(-torch.arange(NT-1)[:,None]/3))
        self.gates=nn.Parameter(torch.zeros(4,64))

    def forward(self,q):
        # q contains only predicted fields plus the supplied initial condition.
        if q.shape[1:]!=(NX,NT):raise ValueError(q.shape)
        v=q.transpose(1,2).contiguous()
        u=torch.fft.rfft(v)[...,1:65]
        b=torch.fft.rfft(v.square())[...,1:65]*self.flux
        # Trapezoidal nonlinear flux in the integrating-factor frame.
        defect=self.decay*(u[:,:-1]+b[:,:-1])+b[:,1:]-u[:,1:]
        a,c,d,e=self.gates.tanh().unbind()
        gain=self.early*a+(1-self.early)*c
        smooth=.025*(self.early*d+(1-self.early)*e)
        delta=gain*defect+smooth*u[:,1:]
        # Omit DC and leave t=0 untouched.
        coeff=torch.nn.functional.pad(delta,(1,NX//2-64))
        change=torch.fft.irfft(coeff,n=NX).transpose(1,2)
        return torch.cat((q[:,:,:1],q[:,:,1:]+change),2)

def predict_high(m,h,x,readout):
    import fast_v11 as f
    if m.group!=1:raise ValueError('high viscosity only')
    return readout(f.prediction(m,h,x,1))
