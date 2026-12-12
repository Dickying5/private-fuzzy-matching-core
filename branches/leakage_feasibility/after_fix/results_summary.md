# Round-1 leakage after the engineering fixes: 3 seeds (mean ± std)

Build: B's scaler folded into its centroids (A gets an identity transform); B's Round-2 schedule fixed.
Attackers: `naive` uses no prior; `prior` substitutes population bucket statistics from A's own
traffic for B's scaler (see run_after_fix.py). Same populations and seeds as the pre-fix runs.

## name_only: n_B=10000, k=100, dim=200

- TenSEAL Round 1 on the fixed build vs plaintext model (10 queries/seed): max |err| 6.3e-06, mean rms 3.8e-06

| queries | name_shadow_calibrated AUC | name_shadow_calibrated TPR@1%FPR |
|---|---|---|
| 50 | 0.540 ± 0.008 | 0.018 ± 0.003 |
| 100 | 0.576 ± 0.008 | 0.024 ± 0.002 |
| 200 | 0.603 ± 0.010 | 0.028 ± 0.002 |
| 500 | 0.603 ± 0.009 | 0.027 ± 0.003 |
| 1000 | 0.603 ± 0.009 | 0.027 ± 0.003 |
| 4000 | 0.603 ± 0.009 | 0.027 ± 0.003 |
| active | 0.603 ± 0.009 | 0.027 ± 0.003 |

## multi: n_B=10000, k=100, dim=3272

- TenSEAL Round 1 on the fixed build vs plaintext model (10 queries/seed): max |err| 8.3e-06, mean rms 4.7e-06

| queries | name_shadow_calibrated AUC | name_shadow_calibrated TPR@1%FPR | naive_tuple_routed AUC | naive_tuple_routed TPR@1%FPR | prior_tuple_routed AUC | prior_tuple_routed TPR@1%FPR | prior_dob_phone_scan_all_clusters AUC | prior_dob_phone_scan_all_clusters TPR@1%FPR |
|---|---|---|---|---|---|---|---|---|
| 1000 | 0.596 ± 0.006 | 0.032 ± 0.008 | 0.750 ± 0.006 | 0.085 ± 0.006 | 0.725 ± 0.002 | 0.036 ± 0.018 | 0.580 ± 0.022 | 0.012 ± 0.007 |
| 2000 | 0.730 ± 0.009 | 0.088 ± 0.014 | 0.934 ± 0.003 | 0.323 ± 0.059 | 0.873 ± 0.003 | 0.514 ± 0.021 | 0.840 ± 0.025 | 0.129 ± 0.057 |
| 3000 | 0.782 ± 0.008 | 0.110 ± 0.013 | 0.939 ± 0.009 | 0.077 ± 0.020 | 0.987 ± 0.003 | 0.890 ± 0.096 | 0.970 ± 0.005 | 0.349 ± 0.042 |
| 4000 | 0.783 ± 0.009 | 0.110 ± 0.014 | 0.939 ± 0.008 | 0.064 ± 0.020 | 0.988 ± 0.003 | 0.896 ± 0.092 | 0.972 ± 0.006 | 0.390 ± 0.050 |
| 8000 | 0.783 ± 0.009 | 0.111 ± 0.015 | 0.940 ± 0.008 | 0.101 ± 0.032 | 0.988 ± 0.003 | 0.896 ± 0.092 | 0.972 ± 0.005 | 0.397 ± 0.041 |
| 16000 | 0.783 ± 0.009 | 0.111 ± 0.015 | 0.940 ± 0.008 | 0.099 ± 0.038 | 0.988 ± 0.003 | 0.896 ± 0.092 | 0.972 ± 0.005 | 0.397 ± 0.041 |
| active | 0.783 ± 0.009 | 0.111 ± 0.015 | 0.958 ± 0.003 | 0.059 ± 0.017 | 0.990 ± 0.003 | 0.943 ± 0.051 | 0.972 ± 0.005 | 0.397 ± 0.041 |

## Before vs after (pre-fix numbers from results_seed*.json)

| multi-attribute metric | before fix | after fix, naive | after fix, prior |
|---|---|---|---|
| 0 queries (scaler only), tuple AUC | 0.592 ± 0.004 | 0.5 (nothing sent) | 0.5 (nothing sent) |
| passive 2000, tuple routed auc | 0.851 ± 0.003 | 0.934 ± 0.003 | 0.873 ± 0.003 |
| passive 2000, tuple routed tpr@1%fpr | 0.550 ± 0.012 | 0.323 ± 0.059 | 0.514 ± 0.021 |
| passive 2000, tuple routed tpr@0.1%fpr | 0.197 ± 0.115 | 0.073 ± 0.027 | 0.098 ± 0.010 |
| passive 4000, tuple routed auc | 0.990 ± 0.002 | 0.939 ± 0.008 | 0.988 ± 0.003 |
| passive 4000, tuple routed tpr@1%fpr | 0.931 ± 0.060 | 0.064 ± 0.020 | 0.896 ± 0.092 |
| passive 4000, tuple routed tpr@0.1%fpr | 0.406 ± 0.072 | 0.001 ± 0.001 | 0.304 ± 0.054 |
| passive 16000, tuple routed auc | 0.990 ± 0.002 | 0.940 ± 0.008 | 0.988 ± 0.003 |
| passive 16000, tuple routed tpr@1%fpr | 0.939 ± 0.054 | 0.099 ± 0.038 | 0.896 ± 0.092 |
| passive 16000, tuple routed tpr@0.1%fpr | 0.406 ± 0.073 | 0.004 ± 0.006 | 0.303 ± 0.054 |
| active, tuple routed auc | 0.990 ± 0.003 | 0.958 ± 0.003 | 0.990 ± 0.003 |
| active, tuple routed tpr@1%fpr | 0.935 ± 0.062 | 0.059 ± 0.017 | 0.943 ± 0.051 |
| active, tuple routed tpr@0.1%fpr | 0.409 ± 0.072 | 0.003 ± 0.002 | 0.359 ± 0.071 |
| passive 4000, tuple routed tpr@natural_thr | 0.986 ± 0.006 | n/a | 0.935 ± 0.018 |
| passive 4000, tuple routed fpr@natural_thr | 0.011 ± 0.003 | n/a | 0.011 ± 0.003 |
| active, tuple routed tpr@natural_thr | 0.987 ± 0.006 | n/a | 0.986 ± 0.006 |
| active, tuple routed fpr@natural_thr | 0.011 ± 0.003 | n/a | 0.011 ± 0.003 |
| name only, active, name AUC | 0.603 ± 0.009 | 0.603 ± 0.009 | same |
