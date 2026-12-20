"""Run from project root after building. Requires Pillow and NumPy."""
import csv, hashlib, io, os, random, subprocess, sys, tempfile
from pathlib import Path
from statistics import median
import numpy as np
from PIL import Image

R = Path("results")
R.mkdir(exist_ok=True)
workers = (1, 2, 4, 8, 16)
trials = 9
sizes = (256, 1024, 2048, 4096, 8000)
extra_datasets = ("moon.pgm", "astronaut.png", "hubble_2048.pgm", "coffee_4096.pgm")
runs, checks, transcript = [], [], []

def execute(mode, p, args, sched="static"):
    exe = "./" + mode + (".exe" if os.name == "nt" else "")
    cmd = (["mpiexec", "-n", str(p)] if mode == "mpi" else []) + [exe] + list(map(str, args))
    env = dict(os.environ, OMP_NUM_THREADS=str(p), OMP_DYNAMIC="FALSE", OMP_SCHEDULE=sched)
    result = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE, check=True, timeout=180)
    if args[0] == "--test":
        prefix = f"OMP_NUM_THREADS={p} " if mode == "omp" else ""
        transcript.append(prefix + " ".join(cmd) + "\n" + result.stdout)
        assert result.stdout.split() == "8 5 11 13 18 18 20 5 8 1 5 8 13 11 15 18 PASS".split()
        return
    rows = list(csv.DictReader(io.StringIO(result.stdout)))
    assert len(rows) == int(args[-1])
    assert all(int(x["workers"]) == p and x["mode"] == mode for x in rows)
    return rows

def reference(path, levels):
    a = np.asarray(Image.open(path))
    if a.ndim == 3:
        r, g, b = a.astype(np.uint32).transpose(2, 0, 1)
        a = ((77*r + 150*g + 29*b) >> 8).astype(np.uint8)
    counts = np.zeros(256, dtype=np.int64)
    for block in np.array_split(a, min(64, len(a))):
        counts += np.bincount(block.ravel(), minlength=256)
    lut = np.floor(counts.cumsum() * (levels - 1) / a.size).astype(np.uint8)
    return lut[a]

def verify(path, levels, configs, out, repeats):
    truth = reference(path, levels)
    baseline = None
    for mode, p, sched in configs:
        rows = execute(mode, p, [path, out, levels, repeats], sched)
        raw = out.read_bytes()
        if baseline is None:
            assert mode == "seq"
            baseline = raw
            np.testing.assert_array_equal(np.asarray(Image.open(out)), truth)
        if raw != baseline:
            raise RuntimeError(f"mismatch: {path}, {mode}, {p}, {sched}")
        label = sched if mode == "omp" else "-"
        checks.append([path.name, levels, mode, p, label, hashlib.sha256(raw).hexdigest(), "PASS"])
        if repeats > 1:
            runs.extend(dict(row, image=path.name, schedule=label) for row in rows)
            print(path.name, mode, p, label, "ms", round(median(float(x["kernel_ms"]) for x in rows), 5), flush=True)

def write_dicts(name, rows):
    with (R/name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def summarize():
    summary, base = [], {}
    for start in range(0, len(runs), trials):
        group = runs[start:start+trials]
        first = group[0]
        row = {k:first[k] for k in ["image","width","height","mode","workers","schedule"]}
        for key in first:
            if key.endswith("_ms"):
                row[key] = median(float(x[key]) for x in group)
        row["io_ms"] = median(float(x["read_ms"])+float(x["write_ms"]) for x in group)
        row["comm_ms"] = median(sum(float(x[k+"_ms"]) for k in
                                   ["bcast","scatter","allreduce","gather"]) for x in group)
        if row["mode"] == "seq":
            base[row["image"]] = row
        for k in ["kernel","total"]:
            s = base[row["image"]][k+"_ms"] / row[k+"_ms"]
            row[k+"_speedup"] = s
            row[k+"_eff_pct"] = 100*s/int(row["workers"])
        summary.append(row)
    write_dicts("medians.csv", summary)

def main():
    append_extra = "--append-datasets" in sys.argv
    if append_extra:
        with (R/"trials.csv").open(newline="") as f:
            runs.extend(r for r in csv.DictReader(f) if r["image"] not in extra_datasets)
        with (R/"checks.csv").open(newline="") as f:
            reader = list(csv.reader(f))
            checks.extend(r for r in reader[1:] if r[0] not in ("hubble_2048.pgm", "coffee_4096.pgm"))
        with tempfile.TemporaryDirectory(dir=".") as folder:
            tmp = Path(folder)
            rng = random.Random(11)
            for name in extra_datasets:
                path = Path("images") / name
                if name in ("hubble_2048.pgm", "coffee_4096.pgm"):
                    stem = name.split("_")[0]
                    execute("seq", 1, [path, R/(stem+"_equalized.png"), 256, 1])
                parallel = [(m,p,"static") for m in ("omp","mpi") for p in workers]
                rng.shuffle(parallel)
                verify(path, 256, [("seq",1,"static")] + parallel, tmp/"out.pgm", trials)
                write_dicts("trials.csv", runs)
                summarize()
        with (R/"checks.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["input","levels","mode","workers","schedule","sha256","status"])
            writer.writerows(checks)
        print(len(runs), "total timed trials and", len(checks), "file checks passed")
        return

    for mode, p in [("seq",1), ("omp",4), ("mpi",3), ("mpi",8)]:
        execute(mode, p, ["--test"])
    (R/"matrix.txt").write_text("\n".join(transcript))
    with tempfile.TemporaryDirectory(dir=".") as folder:
        tmp = Path(folder)
        small = [("seq",1,"static"), ("omp",4,"static"), ("mpi",3,"static"), ("mpi",8,"static")]
        for path in [Path("images/moon.pgm"), Path("images/astronaut.png"),
                     Path("images/hubble_2048.pgm"), Path("images/coffee_4096.pgm")]:
            stem = path.stem.split("_")[0]
            verify(path, 256, small, R/(stem+"_equalized.png"), 1)
        for name, a, levels in [("flat", np.full((1,7),42,np.uint8),256),
                                ("ramp",np.arange(256,dtype=np.uint8).reshape(2,128),17),
                                ("one",np.zeros((1,1),np.uint8),2)]:
            path = tmp/(name+".pgm")
            Image.fromarray(a).save(path)
            verify(path, levels, small, tmp/"check.pgm", 1)
        rng = random.Random(4)
        for w in sizes:
            parallel = [(m,p,"static") for m in ("omp","mpi") for p in workers]
            parallel.append(("omp",8,"dynamic,4096"))
            rng.shuffle(parallel)
            verify(Path(f"images/camera_{w}.pgm"),256,[("seq",1,"static")]+parallel,
                   tmp/"out.pgm",trials)
            write_dicts("trials.csv",runs)
            summarize()
        for name in extra_datasets:
            parallel = [(m,p,"static") for m in ("omp","mpi") for p in workers]
            rng.shuffle(parallel)
            verify(Path("images")/name, 256, [("seq",1,"static")]+parallel, tmp/"out.pgm", trials)
            write_dicts("trials.csv",runs)
            summarize()
    with (R/"checks.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["input","levels","mode","workers","schedule","sha256","status"])
        writer.writerows(checks)
    print(len(runs), "timed trials and", len(checks), "file checks passed")

if __name__ == "__main__":
    main()
