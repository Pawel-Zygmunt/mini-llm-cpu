"""Train a ~17M-param chat model on CPU for a few hours (resumable).
Phase 1 (first 75% of time): mixed pretraining  TinyStories 35% / FineWeb-Edu 35% / chat 30%, loss on all tokens.
Phase 2 (last 25%, overlaps the LR decay): "annealing" on chat-heavy mix 15/15/70, loss only on assistant tokens.
python train_chat.py --hours 4          # rerun the same command after an interruption to resume
"""
import argparse, json, os, time
import numpy as np, torch
from model import Config, GPT, make_optimizers
from common import wsd, setup_cpu

p = argparse.ArgumentParser()
p.add_argument('--name', default='chat17m')
p.add_argument('--d', type=int, default=384); p.add_argument('--L', type=int, default=8)
p.add_argument('--H', type=int, default=6); p.add_argument('--T', type=int, default=512)
p.add_argument('--B', type=int, default=32); p.add_argument('--hours', type=float, default=4.0)
p.add_argument('--muon_lr', type=float, default=0.03); p.add_argument('--adam_lr', type=float, default=0.03)
p.add_argument('--cooldown', type=float, default=0.45); p.add_argument('--anneal', type=float, default=0.25)
p.add_argument('--ckpt_min', type=float, default=10.0); p.add_argument('--compile', type=int, default=1)
p.add_argument('--threads', type=int, default=None); p.add_argument('--bf16', type=int, default=-1)
p.add_argument('--data', default='data/chat/'); p.add_argument('--seed', type=int, default=0)
a = p.parse_args(); torch.manual_seed(a.seed)
has = setup_cpu(a.threads); bf16 = has if a.bf16 == -1 else bool(a.bf16)
cfg = Config(V=8192, d=a.d, L=a.L, H=a.H, T=a.T)
model = GPT(cfg); n = sum(p_.numel() for p_ in model.parameters())
opts = make_optimizers(model, True, a.muon_lr, a.adam_lr, bf16=bf16)
fwd = torch.compile(model) if a.compile else model
src = {k: np.memmap(a.data + k + '.bin', dtype=np.uint16, mode='r') for k in ['ts', 'fw', 'chat', 'ts_val', 'fw_val', 'chat_val']}
msk = {k: np.memmap(a.data + k + '.mask', dtype=np.uint8, mode='r') for k in ['chat', 'chat_val']}
MIX_PRE = {'ts': 0.35, 'fw': 0.35, 'chat': 0.30}; MIX_ANNEAL = {'ts': 0.15, 'fw': 0.15, 'chat': 0.70}

def batch(mix, B, T, rng, masked=False, split=''):
    names = list(mix); pr = np.array([mix[k] for k in names]); which = rng.choice(len(names), B, p=pr / pr.sum())
    xs, ys = [], []
    for w in which:
        k = names[w] + split; arr = src[k]; i = int(rng.integers(0, len(arr) - T - 1))
        x = torch.from_numpy(arr[i:i + T + 1].astype(np.int64)); y = x[1:].clone()
        if masked and names[w] == 'chat': y[torch.from_numpy(msk[k][i + 1:i + T + 1].astype(np.bool_)) == 0] = -100
        xs.append(x[:-1]); ys.append(y)
    return torch.stack(xs), torch.stack(ys)

@torch.no_grad()
def evaluate(n_tok=524288):
    model.eval(); out = {}
    for name, masked in [('ts', False), ('fw', False), ('chat', True)]:
        r = np.random.default_rng(123); k = max(1, n_tok // (32 * a.T)); tot = 0.0
        for _ in range(k):
            x, y = batch({name: 1}, 32, a.T, r, masked, '_val')
            with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16): tot += fwd(x, y).item()
        out[name] = round(tot / k, 4)
    model.train(); return out

os.makedirs('checkpoints', exist_ok=True); CK = f'checkpoints/{a.name}_resume.pt'
step = tokens = 0; elapsed = 0.0; log = []; rng = np.random.default_rng(a.seed)
if os.path.exists(CK):
    ck = torch.load(CK, weights_only=False); model.load_state_dict(ck['model'])
    for o, s in zip(opts, ck['opts']): o.load_state_dict(s)
    step, tokens, elapsed, log = ck['step'], ck['tokens'], ck['elapsed'], ck['log']; rng = np.random.default_rng(a.seed + step)
    print(f'resumed at step {step} ({elapsed/60:.0f} min)')
print(f'{a.name}: {n/1e6:.2f}M params, bf16={bf16}, threads={torch.get_num_threads()}', flush=True)
save = lambda: torch.save(dict(model=model.state_dict(), opts=[o.state_dict() for o in opts], step=step, tokens=tokens,
                               elapsed=elapsed, log=log, config=vars(cfg)), CK)
budget = a.hours * 3600; t0 = time.time() - elapsed; last = time.time()
while (elapsed := time.time() - t0) < budget:
    frac = elapsed / budget; m = wsd(frac, 0.01, a.cooldown); anneal = frac >= 1 - a.anneal
    for o in opts:
        for g in o.param_groups: g['lr'] = g['base_lr'] * m
    opts[0].param_groups[0]['momentum'] = 0.85 + 0.10 * min(1, frac / 0.03)
    x, y = batch(MIX_ANNEAL if anneal else MIX_PRE, a.B, a.T, rng, masked=anneal)
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=bf16): loss = fwd(x, y)
    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    for o in opts: o.step()
    model.zero_grad(set_to_none=True); step += 1; tokens += a.B * a.T
    if step % 100 == 0: print(f'step {step} | {elapsed/60:.0f} min | loss {loss.item():.3f} | lr x{m:.2f} | {tokens/elapsed:,.0f} tok/s {"| ANNEAL" if anneal else ""}', flush=True)
    if step % 1000 == 0: ev = evaluate(65536); log.append((step, round(elapsed), tokens, ev)); print('EVAL', ev, flush=True)
    if time.time() - last > a.ckpt_min * 60: save(); last = time.time()
ev = evaluate(); print('RESULT', json.dumps(dict(params=n, steps=step, tokens=tokens, val=ev)))
log.append((step, round(elapsed), tokens, ev)); save()
torch.save(dict(model={k: v.bfloat16() if v.is_floating_point() else v for k, v in model.state_dict().items()},
                config=vars(cfg), log=log), f'checkpoints/{a.name}.pt')   # bf16 weights: half the size
