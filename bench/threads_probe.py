"""Times numers with 1 thread, one per core and one per logical processor. Temporary."""

import json
import os
import subprocess
import sys

WORK = r'''
import json, sys, time, numpy as np, numers as nr
r = np.random.default_rng(0); W = nr.asarray
A, B, C = W(r.random((1000, 1000))), W(r.random((316, 316))), W(r.random((500, 500))); S = C + C.T
a, b, i = W(r.random(10**6)), W(r.random(10**6)), W(r.integers(0, 10**6, 10**6)); m = W(r.random(10**6) < 0.5)
big, k = W(r.random(10**7)), W(r.random(10**5))
A3, B3 = W(r.random((1000, 1000), 'f')), W(r.random((500, 500)) + 1j * r.random((500, 500))); P = C @ C.T + nr.eye(500) * 500; v = W(r.random(1000)); st = W(r.random((2000, 40, 40)))
im = W(r.integers(0, 1000, 3000)); ii = W(r.integers(0, 10**9, 10**6)); s6 = nr.sort(a); T = W(r.random((200, 100))); D = W(r.random((3000, 3000))); q = W(r.random((1024, 1024))); f4 = a.astype('f'); L = nr.linalg
ops = {"a@b 100": lambda: B[:100, :100] @ B[:100, :100], "a@b 200": lambda: B[:200, :200] @ B[:200, :200], "a@b 316": lambda: B @ B, "a@b 500": lambda: C @ C, "a@b 1000": lambda: A @ A, "f32 @ 1000": lambda: A3 @ A3, "c16 @ 500": lambda: B3 @ B3,
 "stack @": lambda: st @ st, "A@v 1000": lambda: A @ v, "D@v 3000": lambda: D @ D[0], "v.v 1M": lambda: a @ b, "inner": lambda: nr.inner(C, C), "einsum": lambda: nr.einsum('ij,jk->ik', C, C), "tensordot": lambda: nr.tensordot(C, C, 1),
 "inv 200": lambda: L.inv(B[:200, :200]), "inv 500": lambda: L.inv(C), "solve 500": lambda: L.solve(C, C), "det 1000": lambda: L.det(A), "chol 500": lambda: L.cholesky(P), "qr 500": lambda: L.qr(C), "eigh 200": lambda: L.eigh(S[:200, :200]), "eigh 500": lambda: L.eigh(S), "eigvalsh 500": lambda: L.eigvalsh(S), "svd 200": lambda: L.svd(C[:200, :200]), "eig 200": lambda: L.eig(C[:200, :200]), "lstsq": lambda: L.lstsq(T, T[:, 0], rcond=None),
 "fft2 1024": lambda: nr.fft.fft2(q), "a[idx] 100K": lambda: a[i[:10**5]], "a[idx] 1M": lambda: a[i], "f4[idx] 1M": lambda: f4[i], "take 1M": lambda: nr.take(a, i), "D[im]": lambda: D[im], "D[:,im]": lambda: D[:, im], "take_along": lambda: nr.take_along_axis(a, i, 0), "a[mask] 1M": lambda: a[m], "where 1M": lambda: nr.where(m, a, b),
 "a*b 200K": lambda: a[:200000] * b[:200000], "a*b 140K": lambda: a[:140000] * b[:140000], "a*b 300K": lambda: a[:300000] * b[:300000], "exp 150K": lambda: nr.exp(a[:150000]), "sum 200K": lambda: a[:200000].sum(), "a<b 200K": lambda: a[:200000] < b[:200000], "a*b 1M": lambda: a * b, "a/b 1M": lambda: a / b, "f4+f4": lambda: f4 + f4, "exp 1M": lambda: nr.exp(a), "a**b 1M": lambda: a ** b, "sqrt 1M": lambda: nr.sqrt(a), "sum 1M": lambda: a.sum(), "max 1M": lambda: a.max(), "sum ax0": lambda: D.sum(0), "sum ax1": lambda: D.sum(1), "std 1M": lambda: a.std(), "D.T copy": lambda: D.T.copy(), "D+D.T": lambda: D + D.T,
 "sort 1M": lambda: nr.sort(a), "sort i8": lambda: nr.sort(ii), "sort 100K": lambda: nr.sort(k), "argsort 1M": lambda: nr.argsort(a), "unique": lambda: nr.unique(ii), "searchsorted": lambda: nr.searchsorted(s6, b)}
out = {}
for name, f in ops.items():
    f(); t = []; end = time.perf_counter() + 0.25
    while len(t) < 5 or time.perf_counter() < end:
        s = time.perf_counter(); f(); t.append(time.perf_counter() - s)
    t.sort(); out[name] = t[len(t) // 2]
print(json.dumps(out))
'''


def cores():
    if sys.platform == "linux":
        import glob

        return len({open(p).read() for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list")})
    if sys.platform == "darwin":
        return int(subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"]))
    text = subprocess.check_output(["powershell", "-c", "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum"])
    return int(text)


def cpu():
    if sys.platform == "linux":
        return next((x.split(":")[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name")), "arm")
    if sys.platform == "darwin":
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return subprocess.check_output(["powershell", "-c", "(Get-CimInstance Win32_Processor).Name"], text=True).strip()


n, p = os.cpu_count(), cores()
print(f"CPU {cpu()}: {p} cores, {n} logical")
counts = ["default", "logical", "cores"]
rows = {c: [] for c in counts}
for _ in range(3):
    for c in counts:
        env = {k: v for k, v in os.environ.items() if k != "NUMERS_NUM_THREADS"}
        if c != "default":
            env["NUMERS_NUM_THREADS"] = str(n if c == "logical" else p)
        rows[c].append(json.loads(subprocess.run([sys.executable, "-c", WORK], env=env, capture_output=True, text=True, check=True).stdout))
best = {c: {k: min(r[k] for r in rs) for k in rs[0]} for c, rs in rows.items()}
print("ms".ljust(14), *(f"{c:>9}" for c in counts), "  default/logical default/cores")
for k in best["cores"]:
    d = best["default"][k]
    print(k.ljust(14), *(f"{best[c][k] * 1e3:9.3f}" for c in counts), f"   {d / best['logical'][k]:5.2f} {d / best['cores'][k]:5.2f}")
