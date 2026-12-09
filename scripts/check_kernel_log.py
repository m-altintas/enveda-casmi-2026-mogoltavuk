"""Pre-submit check of a Kaggle commit log for the 0.531-lineage kernels.

Fetches the log with `kaggle kernels logs`, then reports each required stage marker, the AN2 / analog
audit lines, every Traceback, and the run time. With two kernels it also lists Tracebacks that only the
second has (the base-vs-variant diff the submit rule asks for).

    python scripts/check_kernel_log.py maltintas/casmi-mogoltavuk-pub531 maltintas/casmi-mogoltavuk-pub531p
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

KAGGLE = '/home/maltintas/miniconda3/envs/casmi-2026/bin/kaggle'
# (name, regex): every one must match for a clean commit run
REQUIRED = [
    ('analog stage ran', r"\[analog\] (dumped|\{)"),
    ('snapshot written', r"\[snapshot\] submission_pre_overlay\.csv written"),
    ('e160 applied', r"\[e160_0524_strat_k1_6p_h1n1\] .*\"status\": \"applied\""),
    ('strat applied', r"\[strat\] applied:"),
    ('c2 swap ok', r"\[c2a\] (swap written|commit dry run ok)"),
]
INFO = [r"\[analog\] (model|dumped|\{)", r"\"an2\"", r"\[c2a\]", r"\[strat\] applied", r"done in"]


def fetch(kernel: str, cache: Path) -> str:
    out = cache / (kernel.replace('/', '__') + '.log')
    r = subprocess.run([KAGGLE, 'kernels', 'logs', kernel], capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        sys.exit(f'kaggle kernels logs {kernel} failed: {r.stderr.strip()[:300]}')
    raw = r.stdout
    try:                                    # the log is a JSON list of {stream_name, time, data}
        events = json.loads(raw[raw.index('['):])
        text = ''.join(e.get('data', '') for e in events)
        last_t = max((float(e.get('time', 0)) for e in events), default=0.0)
        text += f'\n__RUNTIME_S__ {last_t:.0f}\n'
    except ValueError:
        text = raw
    out.write_text(text)
    return text


def tracebacks(text: str) -> list[str]:
    blocks = re.findall(r'Traceback \(most recent call last\):\n(?:.*\n){0,40}?\S.*(?:Error|Exception)[^\n]*', text)
    return [b.strip().splitlines()[-1] for b in blocks]


def report(kernel: str, text: str) -> tuple[bool, list[str]]:
    print(f'== {kernel}')
    ok = True
    for name, rx in REQUIRED:
        hit = re.search(rx, text)
        ok &= bool(hit)
        print(f"  [{'OK ' if hit else 'MISSING'}] {name}")
    rt = re.search(r'__RUNTIME_S__ (\d+)', text)
    print(f"  runtime: {int(rt.group(1)) / 60:.1f} min" if rt else '  runtime: ?')
    for line in text.splitlines():
        if any(re.search(rx, line) for rx in INFO):
            print('   |', line[:300])
    for line in text.splitlines():
        if re.search(r"status['\"]: ['\"](error|failed)|NO CHANGE|FAILED|skipped: session time guard", line):
            print('   ? ', line[:300])
    tbs = tracebacks(text)
    print(f'  tracebacks: {len(tbs)}')
    for t in tbs:
        print('   !', t[:200])
    return ok, tbs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('kernels', nargs='+', help='base kernel first, then variants')
    ap.add_argument('--cache', default='build/kernel_logs')
    a = ap.parse_args()
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    results = {k: report(k, fetch(k, cache)) for k in a.kernels}
    base_tbs = set(results[a.kernels[0]][1])
    for k in a.kernels[1:]:
        new = [t for t in results[k][1] if t not in base_tbs]
        print(f'== {k}: tracebacks not in base: {len(new)}')
        for t in new:
            print('   !', t[:200])
    print('VERDICT:', {k: 'clean' if ok else 'NOT clean' for k, (ok, _) in results.items()})


if __name__ == '__main__':
    main()
