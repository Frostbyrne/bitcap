import json
P={(16,1):8432,(16,2):11712,(32,1):23008,(32,2):35712,(64,1):70592}
cfg=[]
for (d,n),p in P.items():
    for r in [2,4,8]:
        N=max(64,int(r*p/(63*7)))
        cfg.append(f"--V 128 --L 64 --d {d} --layers {n} --N {N} --steps 10000 --bs 128 --lr 3e-3")
for d,n in [(16,1),(32,1)]:
    p=P[(d,n)]; N=int(8*p/441)
    cfg.append(f"--V 128 --L 64 --d {d} --layers {n} --N {N} --steps 40000 --bs 128 --lr 3e-3")
    cfg.append(f"--V 128 --L 64 --d {d} --layers {n} --N {N} --steps 10000 --bs 128 --lr 3e-3 --dtype bf16")
    cfg.append(f"--V 128 --L 64 --d {d} --layers {n} --N {N} --steps 10000 --bs 128 --lr 1e-2")
jobs=[cfg[i:i+2] for i in range(0,len(cfg),2)]
json.dump({'jobs':jobs},open('sweeps/s1.json','w'),indent=1); print(len(cfg),len(jobs))
