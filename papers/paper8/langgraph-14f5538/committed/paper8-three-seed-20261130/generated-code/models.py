import torch
from torch import nn
import torch.nn.functional as F

class Block(nn.Module):
    def __init__(self, d=16, heads=4, ff=128, dropout=.2):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.norm1, self.norm2 = nn.BatchNorm1d(d), nn.BatchNorm1d(d)
        self.fc1, self.fc2 = nn.Linear(d, ff), nn.Linear(ff, d)
        self.drop = nn.Dropout(dropout)
    def norm(self, x, layer):
        return layer(x.transpose(1, 2)).transpose(1, 2)
    def forward(self, x):
        a = self.attn(x, x, x, need_weights=False)[0]
        x = self.norm(x + self.drop(a), self.norm1)
        y = self.fc2(self.drop(F.gelu(self.fc1(x))))
        return self.norm(x + self.drop(y), self.norm2)

class PatchTST(nn.Module):
    def __init__(self, lookback, horizon, config=None):
        super().__init__()
        c = config or {}
        self.patch, self.stride = c.get('patch',16), c.get('stride',8)
        d, heads, ff = c.get('d',16), c.get('heads',4), c.get('ff',128)
        n = (lookback-self.patch)//self.stride+2
        self.projection = nn.Linear(self.patch,d)
        self.position = nn.Parameter(torch.empty(1,n,d))
        nn.init.uniform_(self.position,-.02,.02)
        self.blocks = nn.ModuleList([Block(d,heads,ff,.2) for _ in range(3)])
        self.head = nn.Linear(n*d,horizon)
    def forward(self,x):
        b,l,m=x.shape
        x=x.transpose(1,2)
        mean=x.mean(-1,keepdim=True).detach()
        std=torch.sqrt(x.var(-1,unbiased=False,keepdim=True)+1e-5).detach()
        x=(x-mean)/std
        x=F.pad(x,(0,self.stride),mode='replicate').unfold(-1,self.patch,self.stride)
        x=self.projection(x.reshape(b*m,x.shape[-2],self.patch))+self.position
        for block in self.blocks: x=block(x)
        x=self.head(x.transpose(1,2).reshape(b*m,-1)).reshape(b,m,-1)
        return (x*std+mean).transpose(1,2)
