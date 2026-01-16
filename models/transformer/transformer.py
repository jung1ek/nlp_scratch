import torch
from torch import nn
from copy import deepcopy

from encoder import Encoder,EncoderLayer
from decoder import Decoder,DecoderLayer
from blocks import MultiHeadAttention, PositionwiseFeedForward, Embeddings, PositionalEncoding

class EncoderDecoder(nn.Module):

    def __init__(self,src_embed,tgt_embed,encoder,decoder,gen):
        super(EncoderDecoder, self).__init__()
        self.src_embed = src_embed
        self.tgt_embed = tgt_embed
        self.encoder = encoder
        self.decoder = decoder
        self.generator = gen

    def forward(self,x,y,src_mask,tgt_mask):
        return self.decode(y,self.encode(x,src_mask),src_mask,tgt_mask)
    
    def encode(self,x,src_mask):
        return self.encoder(self.src_embed(x),src_mask)
    
    def decode(self,x,m,src_mask,tgt_mask):
        return self.decoder(self.tgt_embed(x),m,src_mask,tgt_mask)
    
class Generator(nn.Module):

    def __init__(self,size,vocab):
        super(Generator,self).__init__()
        self.lin = nn.Linear(size,vocab)
    
    def forward(self,x: torch.Tensor):
        return self.line(x).log_softmax(-1)
    

def make_model(src_vocab,tgt_vocab,d_model,n_heads,d_ffn,dropout):
    c = deepcopy
    attn = MultiHeadAttention(d_model,n_heads,dropout)
    ffn = PositionwiseFeedForward(d_model,d_ffn,dropout)
    pos = PositionalEncoding(d_model,dropout=0.1)
    model = EncoderDecoder(
        nn.Sequential(Embeddings(d_model,src_vocab),c(pos)),
        nn.Sequential(Embeddings(d_model,tgt_vocab),c(pos)),
        Encoder(EncoderLayer(c(attn),c(ffn),dropout)),
        Decoder(DecoderLayer(c(attn),c(attn),c(ffn),dropout)),
        Generator(d_model,tgt_vocab)
    )
    for param in model.parameters():
        if param.dim() > 1:
            nn.init.xavier_uniform(param)
    return model