import torch, zlozona as Z
d = torch.load(f'{Z.DD}/zn.pt'); stoi = {c: i for i, c in enumerate(d['itos'])}
tr = open(f'{Z.DD}/train.txt', encoding='utf-8', errors='ignore').read().replace('<|endoftext|>', '\x03')
t = Z.koduj(tr, stoi); assert torch.equal(t[:len(d['train'])], d['train']), 'niezgodne kodowanie'
d['train'] = t; torch.save(d, f'{Z.DD}/zn200.pt'); print('zn200', len(t), 'inne znaki', (t == 1).float().mean().item())
