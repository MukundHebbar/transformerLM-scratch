import torch
import torch.nn as nn
import torch.nn.functional as F
import math 
import einops 
import einx 

from einops import rearrange, einsum

from collections.abc import Callable, Iterable
from typing import Optional


class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        variance = 2.0/(in_features + out_features)
        self.W = nn.Parameter(torch.empty((out_features, in_features), device=device, dtype=dtype))
        nn.init.trunc_normal_(self.W, std=variance**0.5, mean=0.0, a=-3.0*variance, b=3.0*variance)

    def forward(self, x):
        result = einsum(x, self.W,"... in_features, out_features in_features -> ... out_features" )
        return result
    

class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.E = nn.Parameter(torch.empty((num_embeddings, embedding_dim ), device=device, dtype=dtype))
        variance = 1.0 
        nn.init.trunc_normal_(self.E, std=variance**0.5, mean=0.0, a=-3.0, b=3.0) 

    def forward(self, token_ids: torch.Tensor):
        embeddings = self.E[token_ids]
        return embeddings

class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
         super().__init__()  
         self.epsilon = eps
         self.d_model = d_model
         self.gain = nn.Parameter(torch.ones((1,d_model) ,device = device, dtype=dtype))

    def forward(self, x: torch.Tensor):
        original_type = x.dtype
        x= x.to(torch.float32)
        denominator = torch.sqrt(torch.mean(x**2, dim=-1, keepdim=True) + self.epsilon) # allow it to broadcast later
        # during division 
        x_normed = x*self.gain/denominator
        return x_normed.to(original_type)
    
class SwiGLUFFN(nn.Module): 
    def __init__(self, d_model , d_ffn =None, device=None, dtype=None):
        super().__init__()
        if d_ffn is None:
            d_ffn = int(8/3 * d_model)

        self.w1 = Linear(d_model, d_ffn, device=device, dtype=dtype) 
        self.w3 = Linear(d_model, d_ffn, device=device, dtype=dtype)
        self.w2 = Linear(d_ffn, d_model, device=device, dtype=dtype)   

    def silu(self, x:torch.Tensor):
        return x * torch.sigmoid(x)
    
    def forward(self, x:torch.Tensor):     
        res1 = self.silu(self.w1(x))
        res2 = self.w3(x)

        res3 = res1 * res2
        output = self.w2(res3)
        return output

class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        pos = torch.arange(max_seq_len, device=device,dtype=torch.float32).unsqueeze(1)
        dim = torch.arange(0,d_k, 2 , device=device,dtype=torch.float32)
        inv_freq = 1.0 / (theta **(dim/ d_k)) 
        inv_freq = inv_freq.unsqueeze(0)
        freqs = pos @ inv_freq
        
        self.register_buffer("cos", torch.cos(freqs), persistent=False)
        self.register_buffer("sin", torch.sin(freqs), persistent=False) 

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor):
        x_f = x.float()
        cos = self.cos[token_positions].unsqueeze(-3) 
        sin = self.sin[token_positions].unsqueeze(-3) # allow the head dimension broadcasting
        x_img = rearrange(x_f, "... (d1 d2) -> ... d1 d2" ,d2=2)
        freqs_complex = torch.complex(cos, sin)
        x_complex = torch.view_as_complex(x_img) 

        x_rotated = x_complex * freqs_complex
        x_rotated = torch.view_as_real(x_rotated)

        x_rotated = rearrange(x_rotated, "... d1 d2 -> ... (d1 d2)")
        return x_rotated.to(x.dtype)



    
def Softmax( x:torch.Tensor, dim: int):
        x_max = torch.max(x, dim=dim, keepdim=True) 
        x_exp = torch.exp(x-x_max.values)
        x_exp_sum = torch.sum(x_exp, dim=dim, keepdim=True)
        return x_exp/x_exp_sum
    


def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v:torch.Tensor, mask: torch.Tensor = None):
    d_k = q.shape[-1] 
    original_type = q.dtype
    q_f = q.float()
    k_f = k.float()
    
    attn_matrix = einsum(q_f, k_f,"... q d_k, ... k d_k -> ... q k")
    attn_matrix = attn_matrix / torch.sqrt(torch.tensor(d_k, dtype=torch.float32, device=q.device))
    
    if mask is not None:
        attn_matrix = attn_matrix.masked_fill(mask == 0, float("-inf"))
    
    attn_weights =  Softmax(attn_matrix, dim=-1)
    attn_weights = attn_weights.to(dtype=original_type)
    result = einsum( attn_weights, v, "... i j, ... j d_k -> ... i d_k")
    
    return result.to(original_type)




class multihead_self_attention(nn.Module):
    def __init__(self, d_model: int , num_heads: int, d_k = None, d_v= None, device=None, dtype=None):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        if d_k is None:
            self.d_k = d_model // num_heads
        
        if d_v is None:
            self.d_v = d_model // num_heads
        
        self.num_heads = num_heads

        self.w_q = Linear(d_model, d_model, device=device, dtype=dtype)
        self.w_k = Linear(d_model, d_model, device=device, dtype=dtype)
        self.w_v = Linear(d_model, d_model, device=device, dtype=dtype)
        self.w_o = Linear(d_model, d_model, device=device, dtype=dtype) 

        self.rope = RotaryPositionalEmbedding(theta=100000, d_k=self.d_k, max_seq_len=2048, device=device)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor = None, mask:torch.Tensor = None):
        q = self.w_q(x)
        k = self.w_k(x)
        v = self.w_v(x)  
        seqlen = x.shape[-2]
       
        q = rearrange(q, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads)
        q = self.rope(q, token_positions=token_positions)
        
        k = rearrange(k, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads)
        k = self.rope(k, token_positions=token_positions)

        v = rearrange(v, "... seq_len (num_heads d_v) -> ... num_heads seq_len d_v", num_heads=self.num_heads)
        

        causal_mask = mask
        res = scaled_dot_product_attention(q, k, v, mask=causal_mask)
        res = rearrange(res, "... num_heads seq_len d_v -> ... seq_len ( num_heads d_v)")
        output = self.w_o(res)
        return output
    

class transformer_block(nn.Module):

    def __init__(self, d_model: int, num_heads:int, d_ff: int, device=None, dtype=None):
        super().__init__()
        self.prenorm_attn = RMSNorm(d_model=d_model,  device=device , dtype=dtype )
        self.prenorm_ffn = RMSNorm(d_model=d_model, device=device, dtype=dtype)
        self.mhsa = multihead_self_attention(d_model=d_model, num_heads=num_heads, device=device, dtype=dtype)
        self.ffn = SwiGLUFFN(d_model=d_model, d_ffn=d_ff, device=device, dtype=dtype)
        self.num_heads = num_heads
        self.d_model = d_model
        self.d_ff = d_ff 

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor = None, mask:torch.Tensor=None): 
        y = x + self.mhsa(self.prenorm_attn(x), token_positions=token_positions, mask=mask)
        z = y + self.ffn(self.prenorm_ffn(y))
        return z
    

class transformer_lm(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, num_heads: int, num_layers:int, d_ff: int, device=None, dtype=None):
        super().__init__()

        self.embedding = Embedding(num_embeddings=vocab_size, embedding_dim=d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList([transformer_block(d_ff=d_ff, d_model=d_model,
                        num_heads=num_heads,device=device,dtype=dtype) for _ in range(num_layers)])
        self.norm = RMSNorm(d_model=d_model,device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)

    def forward(self, token_ids: torch.Tensor, token_positions: torch.Tensor = None):
            
            seq_len = token_ids.shape[-1]
            causal_mask = torch.tril(torch.ones((seq_len, seq_len), device=token_ids.device)).bool()
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=token_ids.device)
            x = self.embedding(token_ids)
            for layer in self.layers:
                x = layer(x, token_positions=token_positions, mask=causal_mask)
            logits = self.lm_head(x)
            return logits
        

def cross_entropy(logits: torch.Tensor ,  target: torch.Tensor):
    logits_flattened = rearrange(logits, "... vocab_size -> (...) vocab_size")
    target_flattened = rearrange(target, "... batch -> (...)")

    N = target_flattened.shape[-1]
    max_logits = torch.max(logits_flattened , dim=-1, keepdim=True).values 
    shifted_logits = logits_flattened - max_logits 

    exped = torch.exp(shifted_logits)
    log_sum_exp = torch.log(torch.sum(exped, dim=-1))

    target_logits = logits_flattened[torch.arange(N) , target_flattened]

    loss = -(target_logits - log_sum_exp) 
    loss = loss.mean()
    return loss


class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr": lr}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:
            lr = group["lr"] # Get the learning rate.
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p] # Get state associated with p.
                t = state.get("t", 0) # Get iteration number from the state, or 0.
                grad = p.grad.data # Get the gradient of loss with respect to p.
                p.data -= lr / math.sqrt(t + 1) * grad # Update weight tensor in-place.
                state["t"] = t + 1 # Increment iteration number.
        
        return loss


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, weight_decay=0.0001, eps=1e-8):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr":lr, "beta1":beta1, "beta2":beta2, "weight_decay":weight_decay, "eps":eps}
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None):
        loss = None if closure is None else closure()
        
        for group in self.param_groups:
            
            lr = group["lr"] # Get the learning rate.
            beta1 = group["beta1"]
            beta2 = group["beta2"]
            weight_decay=group["weight_decay"]
            eps=group["eps"]

            for p in group["params"]:

                if p.grad is None:
                    continue

                grad = p.grad.data        
                state = self.state[p]

                if len(state) == 0:
                    state["t"]=0
                    state["m"]=torch.zeros_like(p.data, dtype=torch.float32)
                    state["v"]=torch.zeros_like(p.data, dtype=torch.float32)
                
            
                t = state["t"]+1
                m = state["m"]
                v=state["v"]
                
                if weight_decay != 0: 
                    p.data.mul_(1- lr*weight_decay)

                m.mul_(beta1)
                m.add_(grad, alpha=1-beta1)    
                
                v.mul_(beta2)
                v.addcmul_(grad,grad ,value=1-beta2)

                bias_correction2 = math.sqrt(1-beta2**t)
                bias_correction1 = (1-beta1**t)**-1
                step_size = lr*bias_correction1*bias_correction2

                denom = v.sqrt().add_(eps) 
                p.data.addcdiv_(m,denom, value=-step_size)
                
                state["m"]=m
                state["v"]=v
                state["t"]=t

        return loss


class CosineAnnealingScheduler(torch.optim.lr_scheduler.LRScheduler):

    def __init__(self, optimizer, T_w=1000, T_c=2000, alpha_min=1e-6, alpha_max=1e-4, last_epoch=-1):
        self.T_w = T_w
        self.T_c = T_c
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max 
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        t = self.last_epoch

        if t <= self.T_w: 
            lr_factor = t/self.T_w
            return [ lr_factor*base_lr for base_lr in self.base_lrs ]
            
        elif t <= self.T_c:
            cosine_factor = (1.0 + math.cos(math.pi * (t-self.T_w) / (self.T_c - self.T_w)))

            return [ self.alpha_min + cosine_factor*((base_lr - self.alpha_min)*0.5) for base_lr in self.base_lrs]  
        
        else:
            return [ self.alpha_min for base_lr in self.base_lrs]
        


def gradient_clipper(parameters, max_norm, eps=1e-6):

    grads = [p.grad.data for p in parameters if p.grad is not None ]

    device = grads[0].device 

    layer_norms = [ (g**2).sum() for g in grads ]
    total_norm = torch.sqrt(torch.stack(layer_norms).sum())

    clip_factor = torch.tensor(max_norm, device=device)/(total_norm+1e-6)
    clip_factor = torch.clamp(clip_factor, 1.0)

    for g in grads:
        g.mul_(clip_factor)

    return total_norm        








        




