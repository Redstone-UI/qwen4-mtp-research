"""Instrumented single-sequence, greedy Qwen4 NextN, llama.cpp 78ab1ed22 Win64."""
import argparse
import ctypes as C
import hashlib
import json
import msvcrt
import os
from pathlib import Path
import sys
from time import perf_counter as now
from mtp_server import PROMPTS, ROOT, DEST

import numpy as np

P, I, B, S, F = C.c_void_p, C.c_int32, C.c_bool, C.c_char_p, C.c_float
FP = C.POINTER(F)
V = 248320


class Override(C.Structure):
    _fields_ = [("tag", I), ("key", C.c_char * 128), ("value", C.c_int64*16)]


class ModelParams(C.Structure):
    _fields_ = [(k,P) for k in ("devices","bufts")] + [(k,I) for k in
        "ngl split load lazy gpu".split()] + [(k,P) for k in "tensor_split progress data kv".split()] + [
        (k,B) for k in "vocab check extra no_host no_alloc mtp".split()]


class ContextParams(C.Structure):
    _fields_ = [(k,I) for k in "ctx batch ubatch seq snapshots outputs per_seq threads tb type scaling pool attention flash".split()] + [
        ("rope", F*6), ("orig", I), ("cb", P), ("data", P), ("k", I), ("v", I),
        ("cache", C.c_size_t), ("share", F), ("abort", P), ("abort_data", P),
        ("embd", B), ("offload_kqv", B), ("no_perf", B), ("op_offload", B),
        ("swa", B), ("unified", B), ("samplers", P), ("ns", C.c_size_t), ("other", P)]


class Embd(C.Structure):
    _fields_ = [("data",P),("rows",C.c_size_t),("cols",C.c_size_t)]


class Runner:
    def __init__(self, dll, model, depth, tb=8, ctx=4096, experts=14):
        dll = dll.resolve()
        if (C.sizeof(ModelParams),C.sizeof(ContextParams),C.sizeof(Embd))!=(80,176,24):
            raise RuntimeError("unexpected ABI")
        if hashlib.sha256((dll/"llama.dll").read_bytes()).hexdigest()!="2fa6fcfc0963f7519536cfa42c6822b89678364e8d405d89f0bb2a735f4bcd14":
            raise RuntimeError("requires the pinned Win64 llama.dll")
        self.dir = os.add_dll_directory(str(dll))
        self.gg = C.CDLL(str(dll/"ggml.dll"))
        self.gg.ggml_backend_load_all_from_path.argtypes=[S]
        self.gg.ggml_backend_load_all_from_path(str(dll).encode())
        self.lib = C.CDLL(str(dll/"llama.dll"))
        def bind(name, ret, *types):
            fn = getattr(self.lib, "llama_"+name)
            fn.restype,fn.argtypes = ret,types
            setattr(self,name,fn)
        bind("backend_init",None)
        bind("backend_free",None)
        bind("log_set",None,P,P)
        bind("model_default_params",ModelParams)
        bind("context_default_params",ContextParams)
        bind("model_load_from_splits",P,C.POINTER(S),C.c_size_t,ModelParams)
        bind("model_get_vocab",P,P)
        bind("vocab_n_tokens",I,P)
        bind("model_n_embd_out",I,P)
        bind("model_n_layer_nextn",I,P)
        bind("init_from_model",P,P,ContextParams)
        bind("n_rs_seq",I,P)
        bind("get_memory",P,P)
        bind("memory_clear",None,P,B)
        bind("memory_seq_rm",B,P,I,I,I)
        bind("memory_seq_pos_max",I,P,I)
        bind("set_embeddings_nextn",None,P,B,B)
        bind("get_embeddings_nextn",FP,P)
        bind("batch_ext_init",P,P)
        bind("batch_ext_clear",None,P)
        bind("batch_ext_add_token",I,P,I,I)
        bind("batch_ext_set_output_logits",B,P,I,B)
        bind("batch_ext_set_pos",B,P,I,C.POINTER(I))
        bind("batch_ext_set_embd_state",B,P,I,Embd)
        bind("process",I,P,I,P)
        bind("get_logits",FP,P)
        bind("tokenize",I,P,S,I,C.POINTER(I),I,B,B)
        bind("token_to_piece",I,P,I,C.POINTER(C.c_char),I,I,B)
        bind("vocab_is_eog",B,P,I)
        bind("batch_ext_free",None,P)
        bind("free",None,P)
        bind("model_free",None,P)
        def errors(level, message, unused):
            if level==4 and message:
                sys.stderr.buffer.write(message)
        self.logger=C.CFUNCTYPE(None,I,S,P)(errors)
        self.log_set(self.logger,None)
        self.backend_init()
        self.overrides = (Override*2)()
        self.overrides[0].key=b"qwen4exp.expert_used_count"
        if experts not in (8, 10, 12, 14):
            raise ValueError("unsupported expert setting")
        self.overrides[0].value[0]=experts
        mp = self.model_default_params()
        mp.ngl,mp.load,mp.lazy,mp.extra,mp.mtp,mp.kv = 0,1,2,False,True,C.addressof(self.overrides)
        table = model.with_name(model.name.replace("00001-of-","00002-of-"))
        if model == table or not table.is_file():
            raise ValueError("pass the first shard of a pair")
        self.model = self.model_load_from_splits((S*2)(str(model).encode(),str(table).encode()),2,mp)
        if not self.model:
            raise RuntimeError("model load failed")
        self.vocab = self.model_get_vocab(self.model)
        self.d = self.model_n_embd_out(self.model)
        if (self.vocab_n_tokens(self.vocab),self.d,self.model_n_layer_nextn(self.model))!=(V,8192,1):
            raise ValueError("expected Qwen4 with one NextN layer")
        self.limit,self.depth = ctx,depth
        self.contexts, self.batches, self.memory = [],[],[]
        for side in (0,1):
            cp=self.context_default_params()
            cp.type,cp.ctx,cp.batch,cp.ubatch,cp.threads,cp.tb = side,ctx,512,256,8,tb
            cp.snapshots,cp.op_offload = (0 if side else depth),False
            c=self.init_from_model(self.model,cp)
            if not c or (not side and self.n_rs_seq(c)<depth):
                raise RuntimeError("context or rollback unavailable")
            self.set_embeddings_nextn(c,True,bool(side))
            self.contexts.append(c)
            self.batches.append(self.batch_ext_init(c))
            self.memory.append(self.get_memory(c))
        self.reset()

    def reset(self):
        self.pos=[0,0]
        for m in self.memory:
            self.memory_clear(m,True)

    def close(self):
        for b,c in reversed(list(zip(self.batches,self.contexts))):
            self.batch_ext_free(b)
            self.free(c)
        self.model_free(self.model)
        self.backend_free()
        self.log_set(None,None)
        self.dir.close()

    def encode(self,text,special=False):
        raw=text.encode()
        buf=(I*(len(raw)+32))()
        n=self.tokenize(self.vocab,raw,len(raw),buf,len(buf),False,special)
        if n<1:
            raise ValueError("empty or invalid prompt")
        return list(buf[:n])

    def piece(self,tok):
        buf=C.create_string_buffer(4096)
        n=self.token_to_piece(self.vocab,int(tok),buf,len(buf),0,False)
        if n<0:
            raise ValueError("invalid token")
        return buf.raw[:n]

    def trim(self,side,end):
        mem=self.memory[side]
        if end>self.pos[side] or (end<self.pos[side] and not self.memory_seq_rm(mem,0,end,-1)):
            raise RuntimeError(f"cannot rewind {side}: {self.pos[side]} -> {end}")
        if self.memory_seq_pos_max(mem,0)!=end-1:
            raise RuntimeError(f"cache mismatch {side}: {self.memory_seq_pos_max(mem,0)} != {end-1}")
        self.pos[side]=end

    def step(self,tokens,out=1,h=None):
        side=int(h is not None)
        ctx,b=self.contexts[side],self.batches[side]
        if not 0<=out<=len(tokens)<=256:
            raise ValueError("batch outside ubatch")
        if side and (h.dtype!=np.float32 or h.shape!=(len(tokens),self.d) or not h.flags.c_contiguous):
            raise ValueError("invalid state matrix")
        self.batch_ext_clear(b)
        for i,t in enumerate(tokens):
            pos=I(self.pos[side]+i)
            if (self.batch_ext_add_token(b,0,int(t))!=i or not self.batch_ext_set_pos(b,i,C.byref(pos))
                or not self.batch_ext_set_output_logits(b,i,i>=len(tokens)-out)):
                raise RuntimeError("invalid token or position")
            if side and not self.batch_ext_set_embd_state(b,i,Embd(h.ctypes.data+i*4*self.d,1,self.d)):
                raise RuntimeError("state injection failed")
        rc=self.process(ctx,1,b)
        if rc:
            raise RuntimeError(f"llama_process side={side} rc={rc}")
        self.pos[side]+=len(tokens)
        if not out:
            return None,None
        logits=np.ctypeslib.as_array(self.get_logits(ctx),shape=(out,V))
        rows=out if side else len(tokens)
        hidden=np.ctypeslib.as_array(self.get_embeddings_nextn(ctx),shape=(rows,self.d))
        return logits,hidden.copy()

    def prefill(self,tokens,draft):
        pending=np.zeros((1,self.d),np.float32)
        for i in range(0,len(tokens),256):
            block=tokens[i:i+256]
            scores,h=self.step(block)
            if draft:
                self.step(block,0,np.vstack((pending,h[:-1])))
            pending=h[-1:]
        return scores[0],pending


def top2(row):
    one=int(row.argmax())
    val=float(row[one])
    row[one]=-np.inf
    two=int(row.argmax())
    row[one]=val
    return [one,two,val-float(row[two])]


def suffix_copy(past, draft, cap):
    """Extend a predicted prefix using the longest matching, entirely known suffix."""
    if len(draft)<2 or not cap:
        return []
    query=past[-12:]+draft
    best=2
    tail=[]
    for end in range(len(past)-1,2,-1):
        if past[end-1]!=query[-1]:
            continue
        k=1
        while k<min(len(query),end) and past[end-k-1]==query[-k-1]:
            k+=1
        if k>best:
            best=k
            tail=past[end:end+min(cap,k-1,3)]
    return tail


def generate(e,tokens,n,width,gate=0.,policy=None,splice=False):
    if not 0<=width<=e.depth or not tokens or not 1<=n<=e.limit-len(tokens):
        raise ValueError("invalid length")
    start=now()
    e.reset()
    scores,pending=e.prefill(tokens,width>0)
    t0=now()
    first=top2(scores)
    eos=e.vocab_is_eog(e.vocab,first[0])
    out=[] if eos else [first[0]]
    rounds=[]
    while not eos and len(out)<n:
        tic=now()
        pos=e.pos[0]
        block=[out[-1]]
        probs,dt,checks=[],[],[]
        h=pending
        horizon=min(width,n-len(out)-1)
        copied=0
        for _ in range(horizon):
            if policy is not None and not policy(rounds,probs):
                break
            if splice and len(probs)>=2:
                tail=suffix_copy(tokens+out,block[1:],horizon-len(probs))
                if tail:
                    for token in tail:
                        if e.vocab_is_eog(e.vocab,token):
                            break
                        block.append(token)
                        copied+=1
                    if copied:
                        break
            t=now()
            r,h=e.step(block[-1:],1,h)
            tok=int(r[0].argmax())
            prob=1./float(np.exp(r[0]-r[0,tok]).sum(dtype=np.float64))
            probs.append(prob)
            dt.append((now()-t)*1000)
            if prob<gate:
                break
            block.append(tok)
            if e.vocab_is_eog(e.vocab,tok):
                break
        t=now()
        scores,states=e.step(block,len(block))
        verify=(now()-t)*1000
        before=len(out)
        accepted=0
        for j,row in enumerate(scores):
            checks.append(top2(row))
            tok=checks[-1][0]
            eos=e.vocab_is_eog(e.vocab,tok)
            if not eos:
                out.append(tok)
            if j+1==len(block) or tok!=block[j+1]:
                break
            accepted+=1
            if eos:
                break
        keep=len(checks)
        t=now()
        if keep<len(block):
            e.trim(0,pos+keep)
        rollback=(now()-t)*1000
        t=now()
        if width and not eos and len(out)<n:
            # The first proposed step used a true target state. Reuse that KV
            # row; overwrite all subsequent approximations with target rows.
            already=int(bool(dt))
            e.trim(1,pos+already)
            if keep>already:
                fixed=states[:keep-1] if already else np.vstack((pending,states[:keep-1]))
                e.step(block[already:keep],0,fixed)
            pending=states[keep-1:keep]
            if e.pos[0]!=e.pos[1]:
                raise RuntimeError("draft clock slipped")
        repair=(now()-t)*1000
        rounds.append(dict(width=len(block)-1,accepted=accepted,p=probs,draft_ms=dt,
                           verify_ms=verify,rollback_ms=rollback,repair_ms=repair,
                           eos=eos,delivered=len(out)-before,ms=(now()-tic)*1000,
                           target=checks,draft=block[1:],copied=copied))
    sec=now()-t0
    emitted=max(0,len(out)-1)
    return dict(width=width,gate=gate,tokens=out,first=first,prefill_ms=(t0-start)*1000,seconds=sec,
                emitted_tps=emitted/sec,tps=(emitted+int(eos and bool(out)))/sec,
                end_to_end_tps=len(out)/(sec+t0-start),eos=eos,rounds=rounds)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--widths",nargs="+",type=int,default=[0,1,3,5])
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--dll",type=Path,default=ROOT.parent/"llama")
    p.add_argument("--out",type=Path,default=DEST/"native")
    p.add_argument("--tokens",type=int,default=64)
    p.add_argument("--tb",type=int,default=8)
    p.add_argument("--gate",type=float,default=0.)
    p.add_argument("--cases",nargs="+",choices=list(PROMPTS),default=list(PROMPTS))
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with (ROOT/"inference.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        e=Runner(args.dll,args.model,max(args.widths),args.tb)
        try:
            generate(e,e.encode("Here is a list of the days of the week:\n"),32,min(3,e.depth))
            for key in args.cases:
                for width in args.widths:
                    r=generate(e,e.encode(PROMPTS[key]),args.tokens,width,args.gate)
                    r.update(name=key,tb=args.tb,snapshots=e.depth)
                    (args.out/f"{key}-w{width}.json").write_text(json.dumps(r,indent=2))
                    print(key,width,round(r["emitted_tps"],3),len(r["rounds"]),r["tokens"][:22],flush=True)
        finally:
            e.close()


if __name__=="__main__":
    main()
