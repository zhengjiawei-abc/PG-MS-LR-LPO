"""Input-conditioned spectral residual gates for the high-viscosity readout."""
import torch
from torch import nn
import torch.nn.functional as F
from burgers_common import NX,NT
from multiviscous import MultiViscous

class AdaptiveMultiViscous(MultiViscous):
    def __init__(self):
        super().__init__()
        self.conditioner=nn.Sequential(nn.Linear(16,32),nn.GELU(),nn.Linear(32,4*64))
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)

    def forward(self,q):
        if q.shape[1:]!=(NX,NT): raise ValueError(q.shape)
        v=q.transpose(1,2).contiguous(); u=torch.fft.rfft(v)[...,1:65]
        b=torch.fft.rfft(v.square())[...,1:65]*self.flux
        defect=self.decay*(u[:,:-1]+b[:,:-1])+b[:,1:]-u[:,1:]
        total=defect
        for stride in (1,2,4,8):
            prior=F.pad(total[:,:-stride],(0,0,stride,0));total=total+prior*self.decay.pow(stride)
        a,c,d,e=self.gates.tanh().unbind()
        delta=(self.early*a+(1-self.early)*c)*defect
        delta=delta+(self.early*d+(1-self.early)*e)*(total-defect)
        # Condition only on the supplied initial frame; no future target leakage.
        ic=torch.fft.rfft(q[:,:,0],dim=1)[:,1:9]
        feat=torch.cat((ic.real,ic.imag),dim=1)
        ga,gc,gd,ge=self.conditioner(feat).view(-1,4,64).tanh().unbind(1)
        delta=delta+(self.early*(ga[:,None,:])+ (1-self.early)*gc[:,None,:])*defect
        delta=delta+(self.early*gd[:,None,:]+(1-self.early)*ge[:,None,:])*(total-defect)
        coeff=F.pad(delta,(1,NX//2-64));change=torch.fft.irfft(coeff,n=NX).transpose(1,2)
        return torch.cat((q[:,:,:1],q[:,:,1:]+change),2)
