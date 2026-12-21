"""Train and test one model in each setting of the paper (MiniROAD, seed 0).

    python examples/quickstart.py --root /data/zerochef
"""
import argparse

import zerochef as zc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder with annotations/, features/ and text/")
    ap.add_argument("--subset", default="egtea")
    ap.add_argument("--model", default="miniroad", choices=["xlstm", "mamba", "miniroad", "protas"])
    args = ap.parse_args()
    zc.configure(root=args.root)

    spec = zc.specialist(args.subset, model=args.model, seed=0)
    gen = zc.generalist(model=args.model, seed=0)
    lodo = zc.lodo(args.subset, model=args.model, seed=0)
    ft = zc.finetune(args.subset, 0.1, model=args.model, seed=0)
    cos = zc.cosine_match(args.subset)

    key = zc.data.get_subset(args.subset).union_key
    rows = {"specialist": spec.summary(), "generalist": gen.summary(by="subset")[key],
            "LODO (zero-shot)": lodo.summary(), "LODO + 10%": ft.summary(),
            "cosine-match": cos.summary()}
    print(f"\n{args.subset}, {args.model}, causal mode filter")
    print(f"{'':18s} {'Acc':>6s} {'Edit':>6s} {'F1@50':>6s}")
    for name, m in rows.items():
        print(f"{name:18s} {m['frame_acc']:6.1f} {m['edit']:6.1f} {m['f1@50']:6.1f}")


if __name__ == "__main__":
    main()
