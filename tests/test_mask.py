"""Optional CPU check with PyTorch installed."""
import torch,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from masked_loss import masked_global_pointer_crossentropy as loss
s=torch.randn((1,2,1,3),requires_grad=True)
y=torch.zeros_like(s)
y[0,0,0,0]=1
mask=torch.zeros_like(s)
mask[0,0,0,:2]=1
loss(y,s,mask).backward()
assert s.grad[0,0,0,0]<0 and s.grad[0,0,0,1]==0
assert s.grad[0,0,0,2]>0 and (s.grad[0,1]>0).all()
print('Negative mask passed. The positive and the other entity type remain supervised.')

