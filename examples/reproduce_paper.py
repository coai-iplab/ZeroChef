"""Reproduce the tables and Figure 4 of the paper.

On one GPU, everything in sequence (results are saved as they come, so the script can be
stopped and restarted):

    python examples/reproduce_paper.py --root /data/zerochef

On several GPUs, give each process a share of the experiments. The LODO models come first,
because fine-tuning starts from them:

    # stage 1, one process per GPU (here 4)
    CUDA_VISIBLE_DEVICES=0 python examples/reproduce_paper.py --root /data/zerochef --worker 0 --workers 4 --lodo-only
    ...
    # stage 2, again one process per GPU, once stage 1 is over
    CUDA_VISIBLE_DEVICES=0 python examples/reproduce_paper.py --root /data/zerochef --worker 0 --workers 4
    ...
    # then print the tables from the saved results
    python examples/reproduce_paper.py --root /data/zerochef --report
"""
import argparse

import zerochef as zc

TABLES = ["table2", "table3", "table4", "table5", "figure4"]


def show(name, seeds, run, figure):
    """Print one table of the paper (with the numbers quoted in the text that come from the same
    experiments), training what is missing if ``run``."""
    p = zc.paper
    outputs = {
        "table2": lambda: [p.table2(seeds, run=run), p.fragmentation(seeds, run=run)],
        "table3": lambda: [p.table3(seeds, run=run)],
        "table4": lambda: [p.table4(seeds, run=run), p.lodo_recovery(seeds, run=run)],
        "table5": lambda: [p.table5(seeds, run=run)],
        "figure4": lambda: [p.figure4(seeds, run=run, plot=figure)],
    }[name]()
    for table in outputs:
        print(table, end="\n\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", required=True, help="folder with annotations/, features/ and text/")
    ap.add_argument("--tables", nargs="*", default=TABLES, choices=TABLES)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--lodo-only", action="store_true", help="run only the LODO experiments")
    ap.add_argument("--report", action="store_true", help="only print the tables (no training)")
    ap.add_argument("--figure", default="figure4.png", help="where to save Figure 4")
    args = ap.parse_args()
    zc.configure(root=args.root)
    seeds = tuple(args.seeds)

    if args.workers > 1 or args.lodo_only:
        jobs = zc.paper.jobs(*args.tables, seeds=seeds)
        if args.lodo_only:
            jobs = [j for j in jobs if j.name.startswith("lodo")]
        mine = [j for j in jobs[args.worker::args.workers] if not j.done()]
        print(f"worker {args.worker} of {args.workers}: {len(mine)} experiments to run")
        for i, job in enumerate(mine):
            print(f"[{i + 1}/{len(mine)}]", end=" ")
            job()
        return

    print(zc.paper.table1(), end="\n\n")
    for name in args.tables:
        show(name, seeds, run=not args.report, figure=args.figure)


if __name__ == "__main__":
    main()
