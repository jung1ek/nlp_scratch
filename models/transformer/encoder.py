import torch
import torch.nn as nn

from blocks import SublayerConnection,clones

class EncoderLayer(nn.Module):
    
    def __init__(self,src_attn,ffn,dropout,**kwargs):
        super(EncoderLayer,self).__init__()
        self.src_attn = src_attn
        self.sublayers = clones(SublayerConnection(dropout),2)
        self.ffn = ffn
    
    def forward(self,x,mask):
        x = self.sublayers[0](x,lambda x: self.src_attn(x,x,x,mask))
        return self.sublayers[1](x,self.ffn)
    
class Encoder(nn.Module):
    def __init__(self, layer,N):
        super().__init__()
        self.layers = clones(layer, N)

    def forward(self,x,src_mask):
        for layer in self.layers:
            x = layer(x,src_mask)
        return x
