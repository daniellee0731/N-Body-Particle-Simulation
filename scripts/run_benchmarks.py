#!/usr/bin/env python3
"""Run the shared CPU benchmark over a standard particle-count sweep."""

import argparse
import pathlib
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--executable", default="build/nbody_benchmark")
    parser.add_argument("--output", default="experiments/results/cpu_scaling.csv")
    parser.add_argument("--scenario", default="plummer")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--threads", type=int, default=0, help="0 runs 1, 2, 4, and 8 threads")
    parser.add_argument(
        "--thread-counts",
        help="comma-separated OpenMP counts, for example 1,2,4,8,16,32",
    )
    parser.add_argument(
        "--counts",
        default="1024,2048,4096,8192,16384",
        help="comma-separated particle counts",
    )
    args = parser.parse_args()

    output = pathlib.Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        args.executable,
        "--backend",
        "all",
        "--scenario",
        args.scenario,
        "--particle-counts",
        args.counts,
        "--steps",
        str(args.steps),
        "--repetitions",
        str(args.repetitions),
        "--output",
        str(output),
    ]
    if args.threads and args.thread_counts:
        parser.error("use either --threads or --thread-counts, not both")
    if args.thread_counts:
        command.extend(["--thread-counts", args.thread_counts])
    elif args.threads:
        command.extend(["--threads", str(args.threads)])
    subprocess.run(command, check=True)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
