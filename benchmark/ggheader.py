import math, re, struct, sys
from collections import Counter
from pathlib import Path
from dataclasses import dataclass
SCALARS = ('B','b','H','h','I','i','f','?','','','Q','q','d')
@dataclass
class Tensor:
    name: str
    dims: tuple
    kind: int
    offset: int
    type_pos: int
    offset_pos: int
    size: int = 0
class GGUF:
    def __init__(self,path,total=None):
        self.path = Path(path)
        length=total or self.path.stat().st_size
        self.meta = {}
        with self.path.open('rb') as f:
            def val(fmt): return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]
            def string(): return f.read(val('Q')).decode('utf8')
            def skip(kind):
                if kind==8:
                    n=val('Q'); f.seek(n,1)
                elif kind==9:
                    elem,n=val('I'),val('Q')
                    if elem not in (8,9): f.seek(n*struct.calcsize('<'+SCALARS[elem]),1)
                    else:
                        for _ in range(n): skip(elem)
                else: f.seek(struct.calcsize('<'+SCALARS[kind]),1)
            assert f.read(4)==b'GGUF' and val('I')==3
            count, nmeta = val('Q'),val('Q')
            for _ in range(nmeta):
                k,t=string(),val('I')
                if t in (8,9) and (k.startswith('tokenizer.') or t==9): skip(t)
                elif t==8: self.meta[k]=string()
                else: self.meta[k]=val(SCALARS[t])
            self.tensors={}
            for _ in range(count):
                k=string(); n=val('I'); dims=tuple(val('Q') for _ in range(n))
                tp=f.tell(); kind=val('I'); op=f.tell(); offset=val('Q')
                self.tensors[k]=Tensor(k,dims,kind,offset,tp,op)
            self.align=self.meta.get('general.alignment',32)
            self.header_end=f.tell()
            self.data=(self.header_end+self.align-1)//self.align*self.align
            ordered=sorted(self.tensors.values(),key=lambda t:t.offset)
            for t, end in zip(ordered,[x.offset for x in ordered[1:]]+[length-self.data]):
                t.size=end-t.offset
if __name__=='__main__':
    for arg in sys.argv[1:]:
        g=GGUF(arg); print(Path(arg).name,g.header_end,g.data,len(g.tensors))
        print({k:v for k,v in g.meta.items() if k in ('general.name','general.file_type','general.architecture','split.count','split.no','split.tensors.count')})
        d={}
        for n,t in g.tensors.items():
            s=re.sub(r'blk\.\d+\.','blk.*.',n); d.setdefault(s,Counter())[(t.kind,round(t.size/1048576,2))]+=1
        print('\n'.join(f'{k} {v}' for k,v in d.items()))
