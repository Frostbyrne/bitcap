| # | config | P | bits/param | bits/param (Morris accounting) | memorized bits | done |
|---|---|---|---|---|---|---|
| 0 | `--V 128 --L 64 --layers 1 --tie 1 --init gpt2 --bs 128 --steps 20000 --lr 3e-3 --d 16 --N 152 --opt adam` | 6384 | 2.868 | 3.035 | 1.831e+04 | yes |
| 1 | `--V 128 --L 64 --layers 1 --tie 1 --init gpt2 --bs 128 --steps 20000 --lr 3e-3 --d 16 --N 152 --opt muon --mlr 0.05` | 6384 | 2.985 | 3.152 | 1.906e+04 | yes |
| 2 | `--V 128 --L 64 --layers 1 --tie 1 --init gpt2 --bs 128 --steps 20000 --lr 3e-3 --d 32 --N 417 --opt adam` | 18912 | 2.840 | 2.994 | 5.371e+04 | yes |
| 3 | `--V 128 --L 64 --layers 1 --tie 1 --init gpt2 --bs 128 --steps 20000 --lr 3e-3 --d 32 --N 417 --opt muon --mlr 0.05` | 18912 | 2.874 | 3.029 | 5.436e+04 | yes |
