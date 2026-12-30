"""Shared helpers: data download, wall-clock LR schedule, CPU setup."""
import os, platform, urllib.request, torch

HF = 'https://huggingface.co/datasets/'

def download(url, path, max_bytes=None):
    """Download (optionally only the first max_bytes) unless the file already exists."""
    if os.path.exists(path): return path
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    req = urllib.request.Request(url, headers={'Range': f'bytes=0-{max_bytes - 1}'} if max_bytes else {})
    print('downloading', url, flush=True)
    with urllib.request.urlopen(req) as r, open(path + '.part', 'wb') as f:
        while chunk := r.read(1 << 20): f.write(chunk)
    os.rename(path + '.part', path); return path

def wsd(frac, warmup=0.03, cooldown=0.45):
    """Warmup-Stable-Decay on the fraction of the *time* budget: linear warmup, flat, linear decay to 0."""
    if frac < warmup: return frac / warmup
    if frac < 1 - cooldown: return 1.0
    return max(0.0, (1 - frac) / cooldown)

def cosine(frac, warmup=0.03):
    import math
    if frac < warmup: return frac / warmup
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, (frac - warmup) / (1 - warmup))))

def setup_cpu(threads=None):
    torch.set_num_threads(threads or os.cpu_count())
    # bf16 autocast is a big win only on CPUs with AMX/AVX512-BF16 (Xeon Sapphire Rapids+) or Apple M-series.
    flags = open('/proc/cpuinfo').read() if os.path.exists('/proc/cpuinfo') else ''
    return 'amx_bf16' in flags or 'avx512_bf16' in flags or platform.system() == 'Darwin'
