"""Full experiment from repository root. On Windows run as a module."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys


def call(job):
    args = job.split()
    cmd = [sys.executable, "-u", "-m", "decision." + args[0] + "4", *args[1:]]
    print("Running " + " ".join(cmd[2:]), flush=True)
    log = Path("out/v4/logs") / (
        ("_".join(args) if args[0] != "inputs" else "inputs") + ".log"
    )
    with log.open("w", encoding="utf8") as f:
        result = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if result.returncode:
        print(log.read_text(encoding="utf8", errors="replace")[-1600:])
        result.check_returncode()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="https://huggingface.co")
    parser.add_argument("--jobs", type=int, default=3)
    opts = parser.parse_args()
    Path("out/v4/logs").mkdir(exist_ok=True, parents=True)
    Path("results/v4").mkdir(exist_ok=True, parents=True)
    call("inputs --endpoint " + opts.endpoint)
    call("cache")
    with ThreadPoolExecutor(max_workers=opts.jobs) as pool:

        def parallel(jobs):
            list(pool.map(call, jobs))

        parallel(["targets"] + [f"train --seeds {s}" for s in range(5)])
        call("heads")
        # Finish writing all shared checkpoints before reading them in other jobs.
        parallel([f"train --seeds {s} --variants risk_ppo" for s in range(5)])
        parallel(
            [f"dagger --seeds {s}" for s in range(5)]
            + [f"router --seeds {s}" for s in range(5)]
            + [
                f"train --encoder {e} --variants base"
                for e in ("local", "random", "random_local")
            ]
        )
        parallel(
            ["dev", "gates", "route_eval"]
            + [f"eval --splits {s}" for s in ("dev", "test", "ood")]
        )
    for job in ("stats", "fresh", "check", "visual", "audit", "predict --export"):
        call(job)
    subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], check=True
    )


if __name__ == "__main__":
    main()
