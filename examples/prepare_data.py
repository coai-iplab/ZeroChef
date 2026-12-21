"""Extract the EgoVideo features of every video and encode every vocabulary.

Run once, in the environment of EgoVideo (see the documentation, "Data preparation"):

    python examples/prepare_data.py --root /data/zerochef \
        --egovideo /opt/EgoVideo/backbone --ckpt /opt/EgoVideo/ckpt_4frames.pth \
        --videos egtea=/videos/EGTEA cmu=/videos/CMU-MMAC meccano=/videos/MECCANO \
                 pc_assembly=/videos/pc_assembly pc_disassembly=/videos/pc_disassembly \
                 epic_tent=/videos/EPIC-Tents

The annotations must already be in <root>/annotations. Features go to <root>/features and
vocabularies to <root>/text. Interrupted runs can be restarted: videos already done are skipped.
"""
import argparse

import zerochef as zc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--root", required=True, help="folder with annotations/; features/ and text/ are written here")
    ap.add_argument("--egovideo", required=True, help="'backbone' folder of the patched EgoVideo repository")
    ap.add_argument("--ckpt", required=True, help="EgoVideo checkpoint ckpt_4frames.pth")
    ap.add_argument("--videos", nargs="*", default=[], metavar="SUBSET=FOLDER",
                    help="video folder of each subset to extract")
    ap.add_argument("--ffmpeg", default="ffmpeg", help="ffmpeg >= 7, used for EPIC-Tents only")
    ap.add_argument("--skip-text", action="store_true", help="do not encode the vocabularies")
    args = ap.parse_args()

    zc.configure(root=args.root)
    for item in args.videos:
        subset, _, folder = item.partition("=")
        zc.features.extract_features(subset, folder, ckpt=args.ckpt, egovideo_root=args.egovideo,
                                     ffmpeg=args.ffmpeg)
    if not args.skip_text:
        zc.features.encode_vocabularies(ckpt=args.ckpt, egovideo_root=args.egovideo)
    zc.check_data()


if __name__ == "__main__":
    main()
