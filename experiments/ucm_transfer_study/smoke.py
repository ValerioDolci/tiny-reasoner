"""Smoke: 1 seed. Misura i tempi (Regola 3) e verifica la pipeline end-to-end:
train AR -> probe -> readout V differenziabile -> grad-norm predittore.

Run: python experiments/ucm_transfer_study/smoke.py
"""
import time

import common as C


def main():
    print(f"device={C.DEV}")

    t0 = time.time()
    model, spec = C.train_seed(seed=0, epochs=20)
    t_train = time.time() - t0
    n_par = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[train] 1 seed, 20 epoche: {t_train:.1f}s | params={n_par:.2f}M | "
          f"max_ctx={spec.max_ctx} chunk_len={spec.chunk_len}")

    t0 = time.time()
    probes = C.build_probes(n_each=30)
    probes = C.filter_probes(spec, probes)
    n_det = sum(1 for p in probes if p["n_sites"] == 1)
    n_multi = sum(1 for p in probes if p["n_sites"] >= 2)
    print(f"[probes] {len(probes)} totali ({n_det} det, {n_multi} multi) "
          f"in {time.time() - t0:.2f}s")

    # readout V su tutti i probe (no grad) + timing
    t0 = time.time()
    vals = [(p["n_sites"], C.eval_V(model, spec, p)) for p in probes]
    print(f"[eval_V] {len(vals)} probe in {time.time() - t0:.2f}s")
    det_v = [v for ns, v in vals if ns == 1]
    multi_v = [v for ns, v in vals if ns >= 2]
    print(f"  V medio  det={sum(det_v)/max(len(det_v),1):.3f}  "
          f"multi={sum(multi_v)/max(len(multi_v),1):.3f}  (atteso det>multi)")

    # predittore grad-norm su un sottoinsieme + timing per backward
    sub = probes[:5] + probes[-5:]
    t0 = time.time()
    out = [(p["n_sites"],) + C.grad_norm_sq(model, spec, p) for p in sub]
    dt = time.time() - t0
    print(f"[grad_norm_sq] {len(sub)} backward in {dt:.2f}s "
          f"({dt/len(sub)*1000:.0f} ms/probe)")
    for ns, s, v in out:
        print(f"  n_sites={ns}  s=||grad||^2={s:.3e}  V={v:.3f}")

    # stima costo studio completo
    n_seeds, n_probes = 18, len(probes)
    est = n_seeds * t_train + n_probes * (dt / len(sub))
    print(f"\n[stima] studio {n_seeds} seed x {n_probes} probe ~ "
          f"{est:.0f}s ({est/60:.1f} min)")


if __name__ == "__main__":
    main()
