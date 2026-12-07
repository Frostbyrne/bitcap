| # | config | P | bits/param | bits/param (Morris accounting) | memorized bits | done |
|---|---|---|---|---|---|---|
| 0 | `--V 128 --L 64 --d 16 --layers 1 --tie 1 --init gpt2 --bs 128 --steps 100000 --eval_every 2500 --N 200 --lr 3e-3` | 6384 | 3.162 | 3.381 | 2.018e+04 | yes |
| 1 | `--V 128 --L 64 --d 16 --layers 1 --tie 1 --init gpt2 --bs 128 --steps 100000 --eval_every 2500 --N 200 --lr 3e-3 --opt muon --mlr 0.05` | 6384 | 3.260 | 3.479 | 2.081e+04 | yes |
| 2 | `--V 128 --L 64 --d 16 --layers 1 --tie 1 --init gpt2 --bs 128 --steps 100000 --eval_every 2500 --N 200 --lr 1e-3` | 6384 | 2.968 | 3.187 | 1.895e+04 | yes |
| 3 | `--V 128 --L 64 --d 16 --layers 1 --tie 1 --init gpt2 --bs 128 --steps 100000 --eval_every 2500 --N 400 --lr 3e-3` | 6384 | 3.365 | 3.804 | 2.148e+04 | yes |
