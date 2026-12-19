# Comparison summary

Manifests read: 30. Mean ± sample std (ddof=1) over seeds.

## Claim A (V-CO vs V-NO, action_mse_direct): **fails**

| dataset | action gap (NO-CO) | pooled std | reproduces | latent gap | latent reproduces (not in verdict) | V-CO latent < copy | V-NO latent < copy |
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
| 10 | 10 | 0.4069 ± 0.0346 | 0.3558 ± 0.00742 |
| 40 | 40 | 0.2435 ± 0.0126 | 0.2301 ± 0.0107 |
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
| latent_mse_model | 0.6892 ± 0.0164 | 0.6646 ± 0.0232 |
| latent_mse_copy | 0.5177 ± 0 | 0.5177 ± 0 |
| action_mse_direct | 0.4069 ± 0.0346 | 0.3558 ± 0.00742 |
| action_mse_selected | 0.6017 ± 0.0281 | 0.6027 ± 0.0135 |
| action_mse_oracle | 0.3477 ± 0.0292 | 0.3051 ± 0.00641 |
| action_mse_random | 0.5863 ± 0.0348 | 0.5352 ± 0.00799 |

### scaling_n40 / pusht

| metric | V-CO (seeds [0, 1, 2]) | V-NO (seeds [0, 1, 2]) |
|---|---|---|
| latent_mse_model | 0.532 ± 0.00559 | 0.6447 ± 0.0244 |
| latent_mse_copy | 0.5016 ± 0 | 0.5016 ± 0 |
| action_mse_direct | 0.2435 ± 0.0126 | 0.2301 ± 0.0107 |
| action_mse_selected | 0.4577 ± 0.0123 | 0.5019 ± 0.012 |
| action_mse_oracle | 0.2157 ± 0.0105 | 0.2041 ± 0.0086 |
| action_mse_random | 0.45 ± 0.0126 | 0.4363 ± 0.0107 |

