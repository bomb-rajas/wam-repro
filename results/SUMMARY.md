# Comparison summary

Manifests read: 30. Mean ± sample std (ddof=1) over seeds.

## Claim A (V-CO vs V-NO, action_mse_direct): **fails**

| dataset | action gap (NO-CO) | pooled std | reproduces | latent gap (uninformative: V-NO video head untrained) | latent reproduces (not in verdict) | V-CO latent < copy | V-NO latent < copy |
|---|---|---|---|---|---|---|---|
| pusht | 0.0007259 | 0.00568 | False | 0.23 | True | True | False |
| aloha_sim_insertion_human | 0.0007826 | 0.00945 | False | 0.2618 | True | True | False |
| svla_so101_pickplace | 0.01077 | 0.00644 | True | 0.7736 | True | True | False |

## Claim B (V-CO only, direct vs imagine-select with oracle goal): **reproduces**

| dataset | direct - selected | pooled std | direct worse (Claim B fails here) |
|---|---|---|---|
| pusht | -0.2098 | 0.00289 | False |
| aloha_sim_insertion_human | -0.208 | 0.00802 | False |
| svla_so101_pickplace | -0.1151 | 0.00249 | False |

## Scaling (pusht, action_mse_direct)

| train_episodes | episodes used | V-CO | V-NO |
|---|---|---|---|
| 10 | 10 | 0.3835 ± 0.0325 | 0.3591 ± 0.00984 |
| 40 | 40 | 0.2492 ± 0.00603 | 0.2372 ± 0.0116 |
| all | 165 | 0.1531 ± 0.00389 | 0.1538 ± 0.00702 |

## Per tag and dataset: all metrics

### claim_a / aloha_sim_insertion_human

| metric | V-CO (seeds [0, 1, 2]) | V-NO (seeds [0, 1, 2]) |
|---|---|---|
| latent_mse_model | 0.324 ± 0.0102 | 0.5858 ± 0.0136 |
| latent_mse_copy | 0.3751 ± 0 | 0.3751 ± 0 |
| action_mse_direct | 0.1916 ± 0.00852 | 0.1924 ± 0.0103 |
| action_mse_selected | 0.3996 ± 0.00749 | 0.427 ± 0.0134 |
| action_mse_oracle | 0.1916 ± 0.00851 | 0.1924 ± 0.0103 |
| action_mse_random | 0.4061 ± 0.00884 | 0.4069 ± 0.0105 |

### claim_a / pusht

| metric | V-CO (seeds [0, 1, 2]) | V-NO (seeds [0, 1, 2]) |
|---|---|---|
| latent_mse_model | 0.4166 ± 0.00177 | 0.6465 ± 0.0115 |
| latent_mse_copy | 0.4986 ± 0 | 0.4986 ± 0 |
| action_mse_direct | 0.1531 ± 0.00389 | 0.1538 ± 0.00702 |
| action_mse_selected | 0.3628 ± 0.00126 | 0.4391 ± 0.0224 |
| action_mse_oracle | 0.1401 ± 0.00346 | 0.1407 ± 0.00638 |
| action_mse_random | 0.3801 ± 0.00434 | 0.3809 ± 0.00735 |

### claim_a / svla_so101_pickplace

| metric | V-CO (seeds [0, 1, 2]) | V-NO (seeds [0, 1, 2]) |
|---|---|---|
| latent_mse_model | 0.3225 ± 0.0101 | 1.096 ± 0.0204 |
| latent_mse_copy | 0.9514 ± 0 | 0.9514 ± 0 |
| action_mse_direct | 0.1343 ± 0.00274 | 0.1451 ± 0.00869 |
| action_mse_selected | 0.2494 ± 0.00221 | 0.2919 ± 0.00896 |
| action_mse_oracle | 0.1326 ± 0.00271 | 0.1431 ± 0.008 |
| action_mse_random | 0.2661 ± 0.00248 | 0.277 ± 0.00851 |

### scaling_n10 / pusht

| metric | V-CO (seeds [0, 1, 2]) | V-NO (seeds [0, 1, 2]) |
|---|---|---|
| latent_mse_model | 0.6678 ± 0.00664 | 0.6441 ± 0.0299 |
| latent_mse_copy | 0.4986 ± 0 | 0.4986 ± 0 |
| action_mse_direct | 0.3835 ± 0.0325 | 0.3591 ± 0.00984 |
| action_mse_selected | 0.5799 ± 0.0313 | 0.5985 ± 0.0134 |
| action_mse_oracle | 0.3285 ± 0.0264 | 0.3075 ± 0.00861 |
| action_mse_random | 0.5604 ± 0.0323 | 0.5359 ± 0.0101 |

### scaling_n40 / pusht

| metric | V-CO (seeds [0, 1, 2]) | V-NO (seeds [0, 1, 2]) |
|---|---|---|
| latent_mse_model | 0.5296 ± 0.00448 | 0.6525 ± 0.0341 |
| latent_mse_copy | 0.4986 ± 0 | 0.4986 ± 0 |
| action_mse_direct | 0.2492 ± 0.00603 | 0.2372 ± 0.0116 |
| action_mse_selected | 0.467 ± 0.0132 | 0.5117 ± 0.0155 |
| action_mse_oracle | 0.2206 ± 0.00496 | 0.2104 ± 0.00966 |
| action_mse_random | 0.4599 ± 0.00608 | 0.4479 ± 0.0119 |

