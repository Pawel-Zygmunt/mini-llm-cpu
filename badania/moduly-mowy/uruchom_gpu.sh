#!/bin/bash
cd "$(dirname "$0")"
jobs_list=()
for seed in 1 2 3 4 5; do
  for c in "brak 0" "L1 0.0003" "przestrzen 0.0003" "L1 0.0001"; do
    set -- $c
    name=$1; [ "$2" = "0.0001" ] && name="L1slabe"
    jobs_list+=("$1 $2 $seed $name")
  done
done
run() { set -- $1; .venv/bin/python -W ignore -c "
import sys,json,time,torch,numpy as np,siec_gpu_gpu
cond,lam,seed,name=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
t0=time.time(); m=siec_gpu.train(cond,lam,seed,8000)
r=siec_gpu.analyse(m,seed); r.update(cond=name,lam=lam,seed=seed,czas=round(time.time()-t0))
torch.save(m.state_dict(),f'wyniki/{name}_{seed}.pt'); json.dump(r,open(f'wyniki/{name}_{seed}.json','w'))
print(name,seed,np.round(r['acc'],3),np.round(r['spec'],1),np.round(r['compact'],2),round(r['Q'],3),flush=True)
" $1 $2 $3 $4; }
export -f run
printf '%s\n' "${jobs_list[@]}" | xargs -P 10 -I{} bash -c 'run "{}"'
echo KONIEC
