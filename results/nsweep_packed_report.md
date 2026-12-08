| # | config | P | bits/param | bits/param (Morris accounting) | memorized bits | done |
|---|---|---|---|---|---|---|
| 0 | `--V 2048 --L 64 --d 32 --layers 1 --tie 1 --init gpt2 --bs 256 --steps 20000 --eval_every 1000 --lr 3e-3 --packed 1 --N 2048` | 80352 | 2.392 | 2.672 | 1.922e+05 | yes |
| 1 | `--V 2048 --L 64 --d 32 --layers 1 --tie 1 --init gpt2 --bs 256 --steps 20000 --eval_every 1000 --lr 3e-3 --packed 1 --N 4096` | 80352 | 2.470 | 3.030 | 1.984e+05 | yes |
| 2 | `--V 2048 --L 64 --d 32 --layers 1 --tie 1 --init gpt2 --bs 256 --steps 20000 --eval_every 1000 --lr 3e-3 --packed 1 --N 8192` | 80352 | 2.454 | 3.576 | 1.972e+05 | yes |
| 3 | `--V 2048 --L 64 --d 32 --layers 1 --tie 1 --init gpt2 --bs 256 --steps 20000 --eval_every 1000 --lr 3e-3 --packed 1 --N 16384` | 80352 | 2.140 | 4.382 | 1.719e+05 | yes |
