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
ops = {"a@b 316": lambda: B @ B, "a@b 1000": lambda: A @ A, "inv 500": lambda: nr.linalg.inv(C), "eigh 500": lambda: nr.linalg.eigh(S),
 "a+b 1M": lambda: a + b, "a+1 10M": lambda: big + 1, "sum 10M": lambda: big.sum(), "sin 100K": lambda: nr.sin(k), "sin 1M": lambda: nr.sin(a), "tanh 1M": lambda: nr.tanh(a),
 "sort 1M": lambda: nr.sort(a), "argsort 1M": lambda: nr.argsort(a), "a[idx] 1M": lambda: a[i], "a[mask] 1M": lambda: a[m], "A.T copy 1M": lambda: A.T.copy(), "cumsum 10M": lambda: big.cumsum()}
out = {}
for name, f in ops.items():
    f(); t = []; end = time.perf_counter() + 0.35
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
counts = sorted({1, max(p // 2, 1), p, n})
rows = {c: [] for c in counts}
for _ in range(3):
    for c in counts:
        env = dict(os.environ, NUMERS_NUM_THREADS=str(c))
        rows[c].append(json.loads(subprocess.run([sys.executable, "-c", WORK], env=env, capture_output=True, text=True, check=True).stdout))
best = {c: {k: min(r[k] for r in rs) for k in rs[0]} for c, rs in rows.items()}
print("ms".ljust(14), *(f"{c:>9}" for c in counts), f"  logical/cores {n}/{p}")
for k in best[1]:
    print(k.ljust(14), *(f"{best[c][k] * 1e3:9.3f}" for c in counts), f"   {best[n][k] / best[p][k]:5.2f}")
