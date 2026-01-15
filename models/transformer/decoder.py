import torch
from torch import nn

from blocks import clones, SublayerConnection

class DecoderLayer(nn.Module):

    def __init__(self,src_attn,self_attn,ffn,dropout):
        super(DecoderLayer,self).__init__()
        self.src_attn = src_attn
        self.self_attn = self_attn
        self.ffn = ffn
        self.sublayers = clones(SublayerConnection(dropout),3)

    def forward(self,x,memory,src_mask,tgt_mask):
        m = memory
        x = self.sublayers[0](x,lambda x: self.self_attn(x,x,x,tgt_mask))
        x = self.sublayers[1](x,lambda x: self.src_attn(x,m,m,src_mask))
        return self.sublayers[3](x,self.ffn)
    

class Decoder(nn.Module):

    def __init__(self,layer,N):
        super(Decoder,self).__init__()
        self.layers = clones(layer,N)
    
    def forward(self,x,memory,src_mask,tgt_mask):
        for layer in self.layers:
            x = layer(x,memory,src_mask,tgt_mask)
        return x
