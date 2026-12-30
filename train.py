"""Train the mini LLM on TinyStories for a fixed wall-clock budget (default 5 minutes) on CPU.
python train.py                       # modern recipe, 5 min
python train.py --preset gpt2         # GPT-2 / nanoGPT baseline for comparison
python train.py --muon 0              # modern architecture, plain AdamW
"""
import argparse, json, math, os, time
import numpy as np, torch
from model import Config, GPT, make_optimizers
from common import wsd, cosine, setup_cpu

p = argparse.ArgumentParser()
p.add_argument('--name', default='tinystories_5min')
p.add_argument('--preset', default='modern', choices=['modern', 'gpt2'])
p.add_argument('--d', type=int, default=256); p.add_argument('--L', type=int, default=6)
p.add_argument('--H', type=int, default=4); p.add_argument('--T', type=int, default=256)
p.add_argument('--B', type=int, default=32); p.add_argument('--minutes', type=float, default=5.0)
p.add_argument('--muon', type=int, default=1)
p.add_argument('--muon_lr', type=float, default=0.03); p.add_argument('--adam_lr', type=float, default=0.03)
p.add_argument('--adamw_lr', type=float, default=None, help='LR when --muon 0 (default 3e-3 modern, 2e-3 gpt2)')
p.add_argument('--cooldown', type=float, default=0.45)
p.add_argument('--compile', type=int, default=1); p.add_argument('--threads', type=int, default=None)
p.add_argument('--bf16', type=int, default=-1, help='-1 = auto (on if CPU has AMX/AVX512-BF16 or is Apple)')
for k in ['qknorm', 'relu2', 'x0', 'gate', 'smear', 'bigram']: p.add_argument('--' + k, type=int, default=None)
p.add_argument('--softcap', type=float, default=None)
p.add_argument('--data', default='data/ts/'); p.add_argument('--seed', type=int, default=0)
a = p.parse_args()
torch.manual_seed(a.seed)
has_bf16 = setup_cpu(a.threads); bf16 = has_bf16 if a.bf16 == -1 else bool(a.bf16)
if a.preset == 'gpt2': a.muon = 0
over = {k: getattr(a, k) for k in ['qknorm', 'relu2', 'x0', 'gate', 'smear', 'bigram', 'softcap'] if getattr(a, k) is not None}
V = json.load(open(a.data + 'tok.json'))['model']['vocab'].__len__()
cfg = Config(preset=a.preset, V=V, d=a.d, L=a.L, H=a.H, T=a.T, **over)
model = GPT(cfg)
n = sum(p_.numel() for p_ in model.parameters())
print(f'{a.name}: {n/1e6:.2f}M params, bf16={bf16}, threads={torch.get_num_threads()}', flush=True)
lr_adamw = a.adamw_lr or (2e-3 if a.preset == 'gpt2' else 3e-3)
opts = make_optimizers(model, a.muon, a.muon_lr, a.adam_lr, lr_adamw, bf16)
fwd = torch.compile(model) if a.compile else model
train = np.memmap(a.data + 'train.bin', dtype=np.uint16, mode='r')
val = np.memmap(a.data + 'valid.bin', dtype=np.uint16, mode='r')
bpt = float(open(a.data + 'bytes_per_token.txt').read())

def batch(src, B, T, rng):
    ix = rng.integers(0, len(src) - T - 1, B)
    x = torch.from_numpy(np.stack([src[i:i + T + 1] for i in ix]).astype(np.int64))
    return x[:, :-1], x[:, 1:]

@torch.no_grad()
def evaluate(tokens=524288):
    model.eval(); r = np.random.default_rng(123); n_ = tokens // (64 * a.T); tot = 0.0
    for _ in range(n_):
        x, y = batch(val, 64, a.T, r)
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16): tot += fwd(x, y).item()
    model.train(); return tot / n_

sched = (lambda f: wsd(f, 0.03, a.cooldown)) if a.preset == 'modern' else cosine
rng = np.random.default_rng(a.seed); budget = a.minutes * 60; step = tokens = 0; t0 = time.time()
while (el := time.time() - t0) < budget:   # the budget includes torch.compile time
    frac = el / budget; m = sched(frac)
    for o in opts:
        for g in o.param_groups: g['lr'] = g['base_lr'] * m
    if a.muon: opts[0].param_groups[0]['momentum'] = 0.85 + 0.10 * min(1, frac / 0.1)  # momentum warmup
    x, y = batch(train, a.B, a.T, rng)
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16): loss = fwd(x, y)
    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    for o in opts: o.step()
    model.zero_grad(set_to_none=True); step += 1; tokens += a.B * a.T
    if step % 50 == 0: print(f'step {step:5d} | {el:5.0f}s | loss {loss.item():.3f} | lr x{m:.2f} | {tokens/el:,.0f} tok/s', flush=True)
vl = evaluate()
res = dict(name=a.name, params=n, steps=step, tokens=tokens, val_loss=round(vl, 4), val_bpb=round(vl / math.log(2) / bpt, 4))
print('RESULT', json.dumps(res))
os.makedirs('checkpoints', exist_ok=True)
torch.save(dict(model=model.state_dict(), config=vars(cfg), result=res), f'checkpoints/{a.name}.pt')
