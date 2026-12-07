| # | config | P | bits/param | bits/param (Morris accounting) | memorized bits | done |
|---|---|---|---|---|---|---|
| 0 | `--V 2048 --L 64 --d 32 --layers 1 --bs 256 --steps 20000 --eval_every 1000 --N 1024 --lr 3e-3 --tie 1 --init torch` | 80352 | 1.814 | 1.954 | 1.457e+05 | yes |
| 1 | `--V 2048 --L 64 --d 32 --layers 1 --bs 256 --steps 20000 --eval_every 1000 --N 1024 --lr 3e-3 --tie 0 --init gpt2` | 145888 | 2.977 | 3.054 | 4.343e+05 | yes |
| 2 | `--V 2048 --L 64 --d 32 --layers 1 --bs 256 --steps 20000 --eval_every 1000 --N 1024 --lr 3e-3 --tie 1 --init gpt2 --opt muon --mlr 0.05` | 80352 | 3.216 | 3.357 | 2.584e+05 | yes |
| 3 | `--V 2048 --L 64 --d 32 --layers 1 --bs 256 --steps 20000 --eval_every 1000 --N 1024 --lr 3e-3 --tie 1 --init gpt2 --seed 1` | 80352 | 3.418 | 3.558 | 2.746e+05 | yes |
