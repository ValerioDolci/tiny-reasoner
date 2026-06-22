"""Smoke test: scan parallelo (Hillis-Steele) == loop sequenziale, per la ricorrenza
diagonale dell'SSM  h_t = a_t·h_{t-1} + b_t  (a=dt, b=(1-dt)·v).
Verifica correttezza + misura speedup. NON tocca ancora il package.
"""
import time
import torch
import torch.nn.functional as F


def loop_scan(a, b):                       # (B,T,D) -> (B,T,D)  h_t = a_t h_{t-1} + b_t
    B, T, D = a.shape
    h = torch.zeros(B, D, dtype=a.dtype, device=a.device)
    outs = []
    for t in range(T):
        h = a[:, t] * h + b[:, t]
        outs.append(h)
    return torch.stack(outs, dim=1)


def parallel_scan(a, b):                   # Hillis-Steele inclusive scan, ~log2(T) passi
    A = a.clone()
    H = b.clone()
    T = a.size(1)
    d = 1
    while d < T:
        A_prev = F.pad(A[:, :T - d], (0, 0, d, 0), value=1.0)   # shift dx d, pad identità (×1)
        H_prev = F.pad(H[:, :T - d], (0, 0, d, 0), value=0.0)   # shift dx d, pad 0 (+0)
        H = A * H_prev + H
        A = A * A_prev
        d *= 2
    return H


def main():
    torch.manual_seed(0)
    for (B, T, D) in [(4, 7, 3), (8, 54, 256), (8, 121, 256)]:
        dt = torch.sigmoid(torch.randn(B, T, D))      # a = dt in (0,1)
        v = torch.randn(B, T, D)
        # includo qualche pad (dt=1, b=0) come nel modello
        if T > 10:
            dt[:, -3:] = 1.0
        a = dt
        b = (1 - dt) * v
        if T > 10:
            b[:, -3:] = 0.0
        ref = loop_scan(a, b)
        par = parallel_scan(a, b)
        err = (ref - par).abs().max().item()
        print(f"B={B} T={T} D={D}  max|loop-parallel| = {err:.2e}  ->  "
              f"{'OK' if err < 1e-4 else 'MISMATCH!!'}")

    # timing su T=121 (come B1.0)
    B, T, D = 64, 121, 256
    a = torch.sigmoid(torch.randn(B, T, D)); b = torch.randn(B, T, D)
    n = 30
    t0 = time.time()
    for _ in range(n):
        loop_scan(a, b)
    tl = (time.time() - t0) / n
    t0 = time.time()
    for _ in range(n):
        parallel_scan(a, b)
    tp = (time.time() - t0) / n
    print(f"\ntiming (B{B} T{T} D{D}, cpu):  loop {tl*1e3:.1f}ms  parallel {tp*1e3:.1f}ms  "
          f"-> speedup {tl/tp:.1f}x")


if __name__ == "__main__":
    main()
