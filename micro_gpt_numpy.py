"""
Train and sample a tiny GPT with NumPy.
Same model and hyperparameters as micro_gpt.py (originally by @karpathy).
NumPy has no autograd, so the backward pass is written by hand.
"""

import os
import random
import numpy as np

random.seed(42)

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
    return np.array([[random.gauss(0, std) for _ in range(nin)] for _ in range(nout)])

state_dict = {'wte': matrix(vocab_size, n_embd), 'wpe': matrix(block_size, n_embd), 'lm_head': matrix(vocab_size, n_embd)}
for i in range(n_layer):
    state_dict[f'layer{i}.attn_wq'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wk'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wv'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.attn_wo'] = matrix(n_embd, n_embd)
    state_dict[f'layer{i}.mlp_fc1'] = matrix(4 * n_embd, n_embd)
    state_dict[f'layer{i}.mlp_fc2'] = matrix(n_embd, 4 * n_embd)
print(f"num params: {sum(p.size for p in state_dict.values())}")

# Model
def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)

def rmsnorm(x):
    scale = (np.mean(x**2, -1, keepdims=True) + 1e-5) ** -0.5
    def backward(dy):
        return dy * scale - x * scale**3 * np.mean(dy * x, -1, keepdims=True)
    return x * scale, backward

def split_heads(x): # (T, n_embd) -> (n_head, T, head_dim)
    return x.reshape(len(x), n_head, head_dim).swapaxes(0, 1)

def merge_heads(x): # (n_head, T, head_dim) -> (T, n_embd)
    return x.swapaxes(0, 1).reshape(x.shape[1], n_embd)

def gpt(tokens):
    """
    Map a sequence of T token ids to logits of shape (T, vocab_size).
    Also return backward(dlogits), which gives the gradient of every parameter.
    """
    T = len(tokens)
    future = np.triu(np.ones((T, T), dtype=bool), k=1)
    x, norm_emb_back = rmsnorm(state_dict['wte'][tokens] + state_dict['wpe'][:T])

    caches = []
    for li in range(n_layer):
        wq, wk, wv, wo, w1, w2 = (state_dict[f'layer{li}.{n}'] for n in ('attn_wq', 'attn_wk', 'attn_wv', 'attn_wo', 'mlp_fc1', 'mlp_fc2'))
        # 1) Multi-head causal self-attention
        h, norm_attn_back = rmsnorm(x)
        q, k, v = (split_heads(h @ w.T) for w in (wq, wk, wv))
        scores = q @ k.swapaxes(-1, -2) / head_dim**0.5
        attn = softmax(np.where(future, -np.inf, scores))
        o = merge_heads(attn @ v)
        x = x + o @ wo.T
        # 2) MLP
        h2, norm_mlp_back = rmsnorm(x)
        z = h2 @ w1.T
        a = np.maximum(z, 0)
        x = x + a @ w2.T
        caches.append((h, norm_attn_back, q, k, v, attn, o, h2, norm_mlp_back, z, a))

    logits = x @ state_dict['lm_head'].T

    def backward(dlogits):
        grads = {name: np.zeros_like(p) for name, p in state_dict.items()}
        grads['lm_head'] = dlogits.T @ x
        dx = dlogits @ state_dict['lm_head']

        for li in reversed(range(n_layer)):
            h, norm_attn_back, q, k, v, attn, o, h2, norm_mlp_back, z, a = caches[li]
            wq, wk, wv, wo, w1, w2 = (state_dict[f'layer{li}.{n}'] for n in ('attn_wq', 'attn_wk', 'attn_wv', 'attn_wo', 'mlp_fc1', 'mlp_fc2'))
            # 2) MLP
            grads[f'layer{li}.mlp_fc2'] = dx.T @ a
            dz = (dx @ w2) * (z > 0)
            grads[f'layer{li}.mlp_fc1'] = dz.T @ h2
            dx = dx + norm_mlp_back(dz @ w1)
            # 1) Attention
            grads[f'layer{li}.attn_wo'] = dx.T @ o
            do = split_heads(dx @ wo)
            dattn = do @ v.swapaxes(-1, -2)
            dscores = attn * (dattn - (attn * dattn).sum(-1, keepdims=True)) / head_dim**0.5
            dq = merge_heads(dscores @ k)
            dk = merge_heads(dscores.swapaxes(-1, -2) @ q)
            dv = merge_heads(attn.swapaxes(-1, -2) @ do)
            grads[f'layer{li}.attn_wq'] = dq.T @ h
            grads[f'layer{li}.attn_wk'] = dk.T @ h
            grads[f'layer{li}.attn_wv'] = dv.T @ h
            dx = dx + norm_attn_back(dq @ wq + dk @ wk + dv @ wv)

        demb = norm_emb_back(dx)
        grads['wpe'][:T] = demb
        np.add.at(grads['wte'], tokens, demb) # accumulates when a token appears more than once
        return grads

    return logits, backward

# Training with Adam
learning_rate, beta1, beta2, eps_adam = 0.01, 0.85, 0.99, 1e-8
m = {name: np.zeros_like(p) for name, p in state_dict.items()} # first moment buffer
v = {name: np.zeros_like(p) for name, p in state_dict.items()} # second moment buffer

num_steps = 1000
for step in range(num_steps):
    doc = docs[step % len(docs)]
    tokens = [BOS] + [uchars.index(ch) for ch in doc] + [BOS]
    n = min(block_size, len(tokens) - 1)
    targets = tokens[1:n+1]

    logits, backward = gpt(tokens[:n])
    probs = softmax(logits)
    loss = -np.log(probs[range(n), targets]).mean()

    dlogits = probs.copy() # gradient of the mean cross-entropy w.r.t. the logits
    dlogits[range(n), targets] -= 1
    grads = backward(dlogits / n)

    lr_t = learning_rate * (1 - step / num_steps) # linear learning rate decay
    for name, p in state_dict.items():
        g = grads[name]
        m[name] = beta1 * m[name] + (1 - beta1) * g
        v[name] = beta2 * v[name] + (1 - beta2) * g**2
        m_hat = m[name] / (1 - beta1 ** (step + 1))
        v_hat = v[name] / (1 - beta2 ** (step + 1))
        p -= lr_t * m_hat / (v_hat ** 0.5 + eps_adam)

    print(f"step {step+1:4d} / {num_steps:4d} | loss {loss:.4f}")

# Inference
temperature = 0.5
print("\n--- inference (new, hallucinated names) ---")
for sample_idx in range(20):
    tokens = [BOS]
    for _ in range(block_size):
        logits, _ = gpt(tokens)
        probs = softmax(logits[-1] / temperature)
        token_id = random.choices(range(vocab_size), weights=probs.tolist())[0]
        if token_id == BOS:
            break
        tokens.append(token_id)
    print(f"sample {sample_idx+1:2d}: {''.join(uchars[t] for t in tokens[1:])}")
