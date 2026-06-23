"""Studio completo: il predittore single-checkpoint s_i = ||dV_i/dtheta||^2 predice
lo spread cross-seed Var_seeds(V_i)? E AGGIUNGE qualcosa oltre i baseline banali?

Pipeline:
  1. addestra N seed AR; per ciascuno calcola V_i (no-grad) e s_i (grad) su tutti i probe
  2. target  : var_i = Var_seeds(V_i)
  3. predittore: s_i (single checkpoint, mediato sui seed e per-seed)
  4. baseline : |mean_seed V_i| (livello), etichetta n_sites (det/multi)
  5. test honesto: Spearman globale + WITHIN-GROUP (det-only, multi-only) per
     controllare l'etichetta + confronto con baseline mean-V.

Run: python experiments/ucm_transfer_study/run_study.py
"""
import json
import os
import time

import numpy as np
import torch

import common as C

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
N_SEEDS = 16
EPOCHS = 20


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    ra = (ra - ra.mean()) / (ra.std() + 1e-12)
    rb = (rb - rb.mean()) / (rb.std() + 1e-12)
    return float((ra * rb).mean())


def main():
    t_start = time.time()
    print(f"device={C.DEV} | N_SEEDS={N_SEEDS} epochs={EPOCHS}")

    # probe fissi (stesso set per tutti i seed) — dal seed di reference del modello 0
    _, spec0 = C.train_seed(seed=0, epochs=1)  # spec rapido per il filtro
    probes = C.filter_probes(spec0, C.build_probes(n_each=40))
    n_sites = np.array([p["n_sites"] for p in probes])
    is_multi = n_sites >= 2
    print(f"probe: {len(probes)} ({(~is_multi).sum()} det, {is_multi.sum()} multi)")

    V = np.zeros((N_SEEDS, len(probes)))   # readout per seed
    S = np.zeros((N_SEEDS, len(probes)))   # grad-norm^2 per seed
    for si in range(N_SEEDS):
        t0 = time.time()
        model, spec = C.train_seed(seed=si, epochs=EPOCHS)
        # NB: i probe sono filtrati su spec0; spec puo' variare di poco fra seed.
        for j, p in enumerate(probes):
            s, v = C.grad_norm_sq(model, spec, p)
            S[si, j] = s
            V[si, j] = v
        del model
        if C.DEV == "mps":
            torch.mps.empty_cache()
        print(f"  seed {si+1}/{N_SEEDS}: {time.time()-t0:.0f}s", flush=True)

    var = V.var(axis=0)                # TARGET: spread cross-seed
    meanV = V.mean(axis=0)
    s_mean = S.mean(axis=0)            # predittore: s mediato sui seed
    log_s_mean = np.log10(s_mean + 1e-12)
    log_var = np.log10(var + 1e-12)

    # --- correlazioni principali ---
    res = {
        "n_seeds": N_SEEDS, "n_probes": len(probes),
        "n_det": int((~is_multi).sum()), "n_multi": int(is_multi.sum()),
        "spearman_s_vs_var_ALL": spearman(s_mean, var),
        "spearman_meanV_vs_var_ALL": spearman(-meanV, var),  # baseline: livello (piu' basso V => piu' var?)
        "spearman_nsites_vs_var": spearman(n_sites, var),    # baseline etichetta
        # WITHIN-GROUP (controlla l'etichetta det/multi)
        "spearman_s_vs_var_DET": spearman(s_mean[~is_multi], var[~is_multi]),
        "spearman_s_vs_var_MULTI": spearman(s_mean[is_multi], var[is_multi]),
        "spearman_meanV_vs_var_MULTI": spearman(-meanV[is_multi], var[is_multi]),
        # predittore per-seed (robustezza alla scelta del checkpoint)
        "spearman_per_seed_s_vs_var": [spearman(S[si], var) for si in range(N_SEEDS)],
    }
    res["spearman_per_seed_median"] = float(np.median(res["spearman_per_seed_s_vs_var"]))

    with open(os.path.join(OUT, "study_results.json"), "w") as f:
        json.dump(res, f, indent=2)
    np.savez(os.path.join(OUT, "matrices.npz"), V=V, S=S, n_sites=n_sites)

    # --- figura ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
        for grp, lab, col in [(~is_multi, "det (1 sito)", "#2a6f97"),
                              (is_multi, "multi (2+ siti)", "#b45309")]:
            ax[0].scatter(log_s_mean[grp], log_var[grp], s=28, alpha=0.75, label=lab, color=col)
        ax[0].set_xlabel("log10  s_i = ||dV/dtheta||^2  (1 checkpoint)")
        ax[0].set_ylabel("log10  Var_seeds(V_i)  (ensemble)")
        ax[0].set_title(f"predittore vs target — Spearman ALL={res['spearman_s_vs_var_ALL']:.2f}")
        ax[0].legend(frameon=False)
        # within multi-only
        ax[1].scatter(log_s_mean[is_multi], log_var[is_multi], s=28, alpha=0.8, color="#b45309")
        ax[1].set_xlabel("log10  s_i  (multi-only)")
        ax[1].set_ylabel("log10  Var_seeds(V_i)")
        ax[1].set_title(f"within MULTI — Spearman={res['spearman_s_vs_var_MULTI']:.2f}\n"
                        f"(baseline mean-V={res['spearman_meanV_vs_var_MULTI']:.2f})")
        fig.tight_layout()
        figpath = os.path.join(OUT, "predictor_vs_target.png")
        fig.savefig(figpath, dpi=130)
        res["figure"] = figpath
        print(f"[fig] {figpath}")
    except Exception as e:
        print(f"[fig] skip: {e}")

    print(f"\n=== RISULTATI ({time.time()-t_start:.0f}s) ===")
    for k, v in res.items():
        if k != "spearman_per_seed_s_vs_var":
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
