| # | config | P | bits/param | bits/param (Morris accounting) | memorized bits | done |
|---|---|---|---|---|---|---|
| 0 | `--V 2048 --L 64 --d 32 --layers 1 --tie 1 --init gpt2 --bs 256 --steps 20000 --eval_every 1000 --lr 3e-3 --N 2048` | 80352 | 3.501 | 3.781 | 2.813e+05 | yes |
| 1 | `--V 2048 --L 64 --d 32 --layers 1 --tie 1 --init gpt2 --bs 256 --steps 20000 --eval_every 1000 --lr 3e-3 --N 4096` | 80352 | 3.697 | 4.258 | 2.97e+05 | yes |
| 2 | `--V 2048 --L 64 --d 32 --layers 1 --tie 1 --init gpt2 --bs 256 --steps 20000 --eval_every 1000 --lr 3e-3 --N 8192` | 80352 | 3.700 | 4.822 | 2.973e+05 | yes |
| 3 | `--V 2048 --L 64 --d 32 --layers 1 --tie 1 --init gpt2 --bs 256 --steps 20000 --eval_every 1000 --lr 3e-3 --N 16384` | 80352 | 3.519 | 5.762 | 2.828e+05 | yes |
