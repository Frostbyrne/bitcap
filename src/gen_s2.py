import json
M={(16,1):8432,(32,1):23008,(32,2):35712}
cfg=[]
for (d,n),p in M.items():
    N=int(8*p/441); b=f"--V 128 --L 64 --d {d} --layers {n} --N {N} --bs 128"
    cfg+= [f"{b} --steps 10000 --opt adam --lr 3e-3",
           f"{b} --steps 10000 --opt muon --lr 3e-3 --mlr 0.02",
           f"{b} --steps 10000 --opt muon --lr 3e-3 --mlr 0.05",
           f"{b} --steps 10000 --opt sgd --lr 0.3",
           f"--V 128 --L 64 --d {d} --layers {n} --N {N} --bs 0 --steps 1000 --opt lbfgs",
           f"{b} --steps 10000 --opt adam --lr 3e-3 --dtype fp64"]
jobs=[cfg[i:i+2] for i in range(0,len(cfg),2)]
json.dump({'jobs':jobs},open('sweeps/s2.json','w'),indent=1); print(len(jobs))
