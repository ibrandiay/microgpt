"""
Train and sample a tiny GPT with PyTorch.
Same model and hyperparameters as micro_gpt.py (originally by @karpathy).
"""

import os
import random
import torch
import torch.nn.functional as F

random.seed(42)
torch.set_default_dtype(torch.float64) # same precision as Python floats

# Dataset
if not os.path.exists('input.txt'):
    import urllib.request
    names_url = 'https://raw.githubusercontent.com/karpathy/makemore/refs/heads/master/names.txt'
    urllib.request.urlretrieve(names_url, 'input.txt')
docs = [l.strip() for l in open('input.txt').read().strip().split('\n') if l.strip()]
random.shuffle(docs)
print(f"num docs: {len(docs)}")

# Tokenizer
uchars = sorted(set(''.join(docs)))
BOS = len(uchars)
vocab_size = len(uchars) + 1
print(f"vocab size: {vocab_size}")

# Parameters
n_embd = 16
n_head = 4
n_layer = 1
block_size = 16
head_dim = n_embd // n_head

def matrix(nout, nin, std=0.08):
    # drawn with `random` so the initial weights are identical to micro_gpt.py
    return torch.tensor([[random.gauss(0, std) for _ in range(nin)] for _ in range(nout)], requires_grad=True)

state_dict = {'wte': matrix(vocab_size, n_embd), 'wpe': matrix(block_size, n_embd), 'lm_head': matrix(vocab_size, n_embd)}
for i in range(n_layer):
    state_dict[f'layer{i}.attn_wq'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wk'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wv'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wo'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.mlp_fc1'] = matrix(4 * n_embd, n_embd)
    state_dict[f'layer{i}.mlp_fc2'] = matrix(n_embd, 4 * n_embd)
params = list(state_dict.values())
print(f"num params: {sum(p.numel() for p in params)}")

# Model
def rmsnorm(x):
    return x * (x.pow(2).mean(-1, keepdim=True) + 1e-5) ** -0.5

def gpt(tokens):
    """Map a sequence of T token ids to logits of shape (T, vocab_size)."""
    T = len(tokens)
    x = rmsnorm(state_dict['wte'][tokens] + state_dict['wpe'][:T])

    for li in range(n_layer):
        # 1) Multi-head causal self-attention
        h = rmsnorm(x)
        q, k, v = (F.linear(h, state_dict[f'layer{li}.attn_w{n}']).view(T, n_head, head_dim).transpose(0, 1) for n in 'qkv')
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + F.linear(attn.transpose(0, 1).reshape(T, n_embd), state_dict[f'layer{li}.attn_wo'])
        # 2) MLP
        h = F.relu(F.linear(rmsnorm(x), state_dict[f'layer{li}.mlp_fc1']))
        x = x + F.linear(h, state_dict[f'layer{li}.mlp_fc2'])

    return F.linear(x, state_dict['lm_head'])

# Training
num_steps = 1000
optimizer = torch.optim.Adam(params, lr=0.01, betas=(0.85, 0.99), eps=1e-8)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 - step / num_steps)

for step in range(num_steps):
    doc = docs[step % len(docs)]
    tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
    n = min(block_size, len(tokens) - 1)

    loss = F.cross_entropy(gpt(tokens[:n]), torch.tensor(tokens[1:n+1]))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    scheduler.step()

    print(f"step {step+1:4d} / {num_steps:4d} | loss {loss.item():.4f}")

# Inference
temperature = 0.5
print("\n--- inference (new, hallucinated names) ---")
for sample_idx in range(20):
    tokens = [BOS]
    for _ in range(block_size):
        with torch.no_grad():
            probs = F.softmax(gpt(tokens)[-1] / temperature, dim=-1)
        token_id = random.choices(range(vocab_size), weights=probs.tolist())[0]
        if token_id == BOS:
            break
        tokens.append(token_id)
    print(f"sample {sample_idx+1:2d}: {''.join(uchars[t] for t in tokens[1:])}")
