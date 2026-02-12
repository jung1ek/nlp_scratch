import collections

class BPETokenizer:

    def __init__(self,vocab,merges):
        self.merges: dict[tuple[int,int],int] = vocab # (int,int)-> new merged index
        self.vocab: dict[int,bytes] = merges # index -> bytes
    
    @staticmethod
    def merge(indices,pair,new_idx):
        # merge the pair from indices into single token, with new idx
        new_indices = []
        i = 0
        while i < len(indices):
            if i< len(indices)-1 and (indices[i],indices[i+1]) == pair:
                new_indices.append(new_idx)
                i+=2
            else:
                new_indices.append(indices[i])
                i+=1
        return new_indices

    @classmethod
    def train_bpe(cls,text,num_merges):
        vocab = {idx: bytes([idx]) for idx in range(256)}
        indices = list(map(int,text.encode(encoding="utf-8")))
        merges: dict[tuple[int,int],int] = {}

        for i in range(num_merges):
            # counts the occurances
            counts = collections.defaultdict(int)
            for idx1,idx2 in zip(indices,indices[1:]):
                counts[(idx1,idx2)] += 1

            # find the most common pair
            pair = max(counts, key=counts.get)
            idx1,idx2 = pair

            # merge the pair
            new_idx = 256+i
            merges[pair] = new_idx
            vocab[new_idx] = vocab[idx1]+vocab[idx2]
            indices = cls.merge(indices,pair,new_idx)
        
        return cls(vocab,merges)

    
    def encode(self,text):
        # encode char 
        indices = list(map(int,text.encode("uft-8")))

        # merge the pair with the single index
        for pair,idx in self.merges.items():
            indices = BPETokenizer.merge(indices,pair,idx)
        return indices

    def decode(self,tokens):
        # bytes tokens
        tokens = b"".join([self.vocab[idx] for idx in tokens])

        # bytes back to str
        text = tokens.decode(encoding="utf-8",errors="replace")
        return text