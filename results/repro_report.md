| # | config | P | bits/param | bits/param (Morris accounting) | memorized bits | done |
|---|---|---|---|---|---|---|
| 0 | `--V 2048 --L 64 --d 32 --layers 1 --tie 1 --init gpt2 --bs 256 --steps 20000 --eval_every 1000 --N 512 --lr 1e-3` | 80352 | 3.113 | 3.183 | 2.502e+05 | yes |
| 1 | `--V 2048 --L 64 --d 32 --layers 1 --tie 1 --init gpt2 --bs 256 --steps 20000 --eval_every 1000 --N 512 --lr 3e-3` | 80352 | 3.311 | 3.381 | 2.66e+05 | yes |
| 2 | `--V 2048 --L 64 --d 32 --layers 1 --tie 1 --init gpt2 --bs 256 --steps 20000 --eval_every 1000 --N 1024 --lr 1e-3` | 80352 | 3.191 | 3.332 | 2.564e+05 | yes |
| 3 | `--V 2048 --L 64 --d 32 --layers 1 --tie 1 --init gpt2 --bs 256 --steps 20000 --eval_every 1000 --N 1024 --lr 3e-3` | 80352 | 3.319 | 3.460 | 2.667e+05 | yes |
