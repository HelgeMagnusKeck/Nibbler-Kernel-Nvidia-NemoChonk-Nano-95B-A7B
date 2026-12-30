"""run.py - runs the kernel's tests: those without a GPU at the same time, those with one after the other.

usage: python tests/run.py cpu|gpu|kernels [--bin <folder with the programs>] [--only name,name] [--via "<command>"]

cpu      no GPU; some read the tokenizer and the headers of the model's files. About a minute.
gpu      loads the model for nearly every test: replies and the engine's state must be the same on every way, and the
         digests the stored ones. About 15 minutes.
kernels  the CUDA kernels on made-up numbers, against float64 or against the forms they stand for. A few minutes.

NANO5_MODEL_DIR names the model's folder, NANO5_TRUNK4_FILE the side file with 4-bit values, NANO5_GOLDEN a folder that
tests/reference/golden.py wrote (tests/devdirs.h); a test whose file is not named is left out. --via runs each GPU program
through another command, for example one that holds a lock on the GPU. The programs come from the target nano5_tests.
"""
import argparse, os, pathlib, shlex, subprocess, sys, time

HERE = pathlib.Path(__file__).resolve().parent
EXE = ".exe" if os.name == "nt" else ""
CPU = {
    "kernel": "kernel_tests",
    "pictures": "pictures_tests",
    "text": "text_tests",
    "chat": "chat_tests",
    "media": "media_tests",
    "reader": "load_reader",
    "ctx-fit": "ctx_fit_test",
    "row-price": "row_price_test",
    "slot-pick": "slot_pick_test",
    "shelf": "shelf_test",
    "setup": "setup_test",
    "views": "views_test --checks-only",
    "corpus": "corpus_test",
    "spec": "spec_test",
}
FAST = "--trunk8 1 --prompt-a8 2 --prompt-moe4 1 --moe-sparse 1 --kv8 1"
GPU = {
    "digests-fast": f"long_check --blocks 40 --n 4112 --k 16 --chunk 8192 --mtp 1 --mtp-hot 32768 {FAST} --expert-s2 1 --engines 2 --dead-ab 1",
    "digests-trunk": f"long_check --blocks 40 --n 8208 --k 16 --chunk 4096 {FAST} --engines 2 --dead-ab 1",
    "golden": "golden --trunk8 1 --head8 1 --mtp 1 --mtp-hot 32768 --timed 24 --moe-sparse 1",
    "engine": "engine_test --mtp 1 --mtp-hot 32768",
    "engine-copy": "engine_test --copy 16 --mtp 1 --mtp-hot 32768 --copy-wide 128",
    "cache": "cache_test --mtp 1",
    "ahead": "ahead_test --mtp 1",
    "snap": "snap_test --mtp 1 --kv8 1",
    "pool": "pool_test --mtp 1",
    "pack": "pack_test --mtp 1",
    "diskcache": f"diskcache_test --mtp 1 --head8 1 {FAST}",
    "slots": "slots --slots 1,8",
    "graph-reads": "graph_reads_test",
    "graph-reads-stored": "graph_reads_test --stored 1",
    "load": "load_check --mtp 1",
    "screen": "screen_test",
    "pixtral": "pixtral_check {model} --compare tests/vision/data",
    "reopen": "reopen_tests",
}
KERNELS = {
    "gdp": "kern_gdp_tests",
    "dsa": "kern_dsa_tests",
    "prod": "kern_prod_tests",
    "prod-a4": "kern_prod_tests a4",
    "argmax-p": "argmax_p_test",
    "expert-cache": "expert_cache_test",
    "host-experts": "host_experts",
    "fuse": "fuse_test",
    "graph-reuse": "graph_reuse_test",
    "s2": "s2_test",
    "w1-a4": "w1_a4",
    "w2-sparse": "w2_sparse",
    "w2-sum": "w2_sum",
}
# What the output must contain: the numbers of the reads, the snapshots, the drafts and the decode steps.
DIGESTS = {
    "digests-fast": "36f44c15bd2f256e 5ba7a9eb6671e6fa 53731aa6b2770869 8e01c9b71a6bfbf0 4299ae33780d0342 fbc9b73250fc0d12",
    "digests-trunk": "39be0c7446ec9178 3104ebf1170de258 83f96a9aae965f53 b9234107563d63eb",
}
NEEDS = dict.fromkeys(["golden", "digests-fast", "digests-trunk"], "NANO5_GOLDEN")

p = argparse.ArgumentParser()
p.add_argument("kind", choices=["cpu", "gpu", "kernels"])
p.add_argument("--bin", type=pathlib.Path, default=HERE.parents[2] / "build" / "main" / "bin")
p.add_argument("--only", default="")
p.add_argument("--via", default="")
a = p.parse_args()
a.bin = a.bin.resolve()
tests = {"cpu": CPU, "gpu": GPU, "kernels": KERNELS}[a.kind]
if a.only:
    tests = {n: tests[n] for n in a.only.split(",")}
for n in [n for n in tests if n in NEEDS and not os.environ.get(NEEDS[n])]:
    print(f"{n}: left out, {NEEDS[n]} is not set")
    tests = {k: v for k, v in tests.items() if k != n}
logs = a.bin / "nano5-logs"
logs.mkdir(exist_ok=True)
via = [s.strip('"') for s in shlex.split(a.via, posix=os.name != "nt")] if a.kind != "cpu" else []


def begin(name):
    program, *rest = tests[name].split()
    rest = [os.environ.get("NANO5_MODEL_DIR", "") if r == "{model}" else r for r in rest]
    log = open(logs / f"{name}.log", "w+", encoding="utf-8", errors="replace")
    command = [*via, a.bin / f"nano5_{program}{EXE}", *rest]
    return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=HERE.parent), log, time.time()


def end(name, process, log, started):
    code = process.wait()
    log.seek(0)
    text = log.read()
    log.close()
    lines = [l for l in text.splitlines() if l.strip()]
    missing = [d for d in DIGESTS.get(name, "").split() if d not in text]
    good = code == 0 and not missing
    print(f"{name}: {'passed' if good else f'FAILED (exit code {code})'}  {time.time() - started:.0f} s", flush=True)
    for line in lines[-2:] if good else [l for l in lines if "FAIL" in l or "ERROR" in l][-10:] + lines[-5:]:
        print("    " + line[:200], flush=True)
    if missing:
        print("    missing in the output: " + " ".join(missing), flush=True)
    return not good


start = time.time()
if a.kind == "cpu":
    failed = sum(end(n, *r) for n, r in [(n, begin(n)) for n in tests])
else:
    failed = sum(end(n, *begin(n)) for n in tests)
print(f"{len(tests) - failed} of {len(tests)} tests passed in {time.time() - start:.0f} s; their output: {logs}")
sys.exit(1 if failed else 0)
