"""Training and evaluation of one temporal module over three folds.

Every subset is split into three folds over videos, stratified by recipe (or by domain on the
union), fixed across models and seeds. For each fold, the other two folds form the training pool,
20% of which is held out for early stopping on the validation edit score; the model of the best
epoch is then tested on the fold. The result keeps the metrics of every test video, so that any
aggregation (per fold, per subset, per recipe) can be computed afterwards.
"""
from __future__ import annotations

import copy
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.dataset import VideoWindowDataset
from ..data.egoprocel import (get_subset, load_subset, load_union, stratified_video_folds,
                              subset_of_recipe, subset_vocab_columns)
from ..data.text_embeddings import load_text_embeddings
from ..evaluation.evaluate import evaluate_videos, mean_metrics
from ..inference.temporal import make_decoder
from ..models import build_model
from .checkpoint import save_checkpoint
from .config import TrainConfig
from ..models.heads import head_logits
from .losses import training_loss


def _split_train_val(pool: list[str], val_fraction: float, seed: int) -> tuple[list[str], list[str]]:
    pool = list(pool)
    np.random.default_rng(seed).shuffle(pool)
    n_val = max(1, int(round(val_fraction * len(pool))))
    return pool[n_val:], pool[:n_val]


def subsample_pool(pool: list[str], recipe_of: dict[str, str], fraction: float,
                   target: str | None, seed: int) -> list[str]:
    """Keep ``fraction`` of the pool videos of subset ``target`` (all videos if ``None``).

    Selection is per recipe, rounding up so that every recipe keeps at least one video, and at
    least two target videos are kept overall (one for training, one for early stopping). Videos of
    other subsets are all kept. With the same seed, smaller fractions keep a subset of the videos
    kept by larger ones.
    """
    def is_target(v):
        return target is None or subset_of_recipe(recipe_of[v]) == target
    by_rec: dict[str, list[str]] = defaultdict(list)
    for v in pool:
        if is_target(v):
            by_rec[recipe_of[v]].append(v)
    rng = np.random.default_rng(seed)
    kept: list[str] = []
    for rec in sorted(by_rec):
        vs = sorted(by_rec[rec])
        rng.shuffle(vs)
        kept += vs[:max(1, int(np.ceil(fraction * len(vs))))]
    n_target = sum(len(vs) for vs in by_rec.values())
    if len(kept) < 2 <= n_target:
        rest = [v for rec in sorted(by_rec) for v in sorted(by_rec[rec]) if v not in kept]
        rng.shuffle(rest)
        kept += rest[:2 - len(kept)]
    return [v for v in pool if not is_target(v)] + kept


def _load_variant(path: str, classes: list[str], device) -> torch.Tensor:
    cls_v, emb_v, _ = load_text_embeddings(path)
    if cls_v != classes:
        raise ValueError(f"{path}: classes differ from those of the vocabulary used in training")
    return torch.from_numpy(emb_v).to(device)


def train_all(cfg: TrainConfig, device: torch.device | str | None = None, log=print) -> dict:
    """Train and test ``cfg`` on the three folds.

    Returns a dictionary with the configuration, the vocabulary, one entry per fold and
    ``records``: one entry per (test video, text vocabulary, full/restricted vocabulary, filter)
    with the metrics of that video. See :class:`zerochef.results.Result`.
    """
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    t0 = time.time()
    seed = cfg.training.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.cuda.manual_seed_all(seed)

    npz_classes, npz_embeds, npz_scale = load_text_embeddings(cfg.text_embeds)
    scale = npz_scale if cfg.loss.logit_scale is None else cfg.loss.logit_scale
    text = torch.from_numpy(npz_embeds).to(device)
    if cfg.holdout:
        if cfg.dataset != "union":
            raise ValueError("holdout requires dataset='union'")
        d = load_union(cfg.ann_root, exclude=cfg.holdout)
        # keep the rows of the classes that remain, in the order of the union without the holdout
        pos = {c: i for i, c in enumerate(npz_classes)}
        missing = [c for c in d["classes"] if c not in pos]
        if missing:
            raise ValueError(f"classes missing from {cfg.text_embeds}: {missing[:3]}")
        text = text[torch.tensor([pos[c] for c in d["classes"]], device=device)]
        log(f"holdout {cfg.holdout}: {len(d['classes']) - 1} key-steps in training "
            f"(of {len(npz_classes) - 1}); those of {cfg.holdout} are never seen")
    else:
        d = load_union(cfg.ann_root) if cfg.dataset == "union" else load_subset(cfg.dataset, cfg.ann_root)
        if npz_classes != d["classes"]:
            raise ValueError(f"{cfg.text_embeds}: classes differ from those of {cfg.dataset}")

    # videos without a feature file are left out
    feat_dir = Path(cfg.features_dir)
    have = {v for v in d["videos"] if (feat_dir / f"{v}.npy").exists()}
    dropped = len(d["videos"]) - len(have)
    if dropped:
        d["videos"] = {v: s for v, s in d["videos"].items() if v in have}
        d["recipe"] = {v: r for v, r in d["recipe"].items() if v in have}
        log(f"{dropped} annotated videos have no features and are left out; {len(have)} remain")

    # rephrased vocabularies, evaluated on the test videos with the same model
    text_variants: dict[str, torch.Tensor] = {}
    if cfg.text_variants:
        if cfg.holdout:
            raise ValueError("text_variants are not used with holdout: evaluate the LODO "
                             "checkpoint on the rephrased vocabulary instead")
        text_variants = {name: _load_variant(p, npz_classes, device)
                         for name, p in cfg.text_variants.items()}

    # paraphrase augmentation: at every step each class takes the row of a random phrasing
    train_stack = None
    if cfg.train_text_variants:
        if cfg.holdout:
            raise ValueError("train_text_variants are not used with holdout")
        if cfg.model.head != "text":
            raise ValueError("train_text_variants require the text head")
        mats = [text] + [_load_variant(p, npz_classes, device) for p in cfg.train_text_variants]
        train_stack = torch.stack(mats)                     # (V, C, D), row 0 is the original

    D = text.shape[1]
    use_text = cfg.model.head == "text"
    text_head = text if use_text else None
    n_out = D if use_text else len(d["classes"])
    win = dict(num_frames=cfg.window.num_frames, stride=cfg.window.stride,
               frame_sample=cfg.window.frame_sample, fps=d.get("fps", 24),
               label_at=cfg.window.label_at)
    main = cfg.inference.filter
    names = [main] + [f for f in cfg.inference.eval_filters if f != main]
    decoders = {f: make_decoder(f, cfg.inference.kernel) for f in names}
    folds = stratified_video_folds(d["recipe"], k=3)

    cls_w = torch.ones(len(d["classes"]), device=device)
    cls_w[0] = cfg.loss.bg_weight

    log(f"{cfg.dataset}{' without ' + cfg.holdout if cfg.holdout else ''}: {len(d['videos'])} "
        f"videos, {len(d['classes']) - 1} key-steps + background, folds "
        f"{[len(f) for f in folds]} | {cfg.model.type}, {cfg.model.head} head, seed {seed} | "
        f"device {device}")

    # restricted vocabulary of the generalist: the key-steps of the video's subset + background
    cols_of = None
    if cfg.eval_restricted:
        if cfg.dataset != "union":
            raise ValueError("eval_restricted only applies to dataset='union'")
        cols = subset_vocab_columns(d["classes"], cfg.ann_root, exclude=cfg.holdout)
        cols_of = {v: cols[subset_of_recipe(r)] for v, r in d["recipe"].items()}
        for v, segs in d["videos"].items():
            outside = {c for _, _, c in segs} - set(cols_of[v])
            assert not outside, f"{v}: annotated classes outside its subset: {sorted(outside)}"

    def subset_of(v: str) -> str:
        return (subset_of_recipe(d["recipe"][v]) if cfg.dataset == "union"
                else get_subset(cfg.dataset).union_key)

    records: list[dict] = []
    fold_info: list[dict] = []
    best_ckpt = None                     # (test edit, fold, state, scale) of the best fold
    for k in range(3):
        test_v = folds[k]
        pool = [v for j in range(3) if j != k for v in folds[j]]
        n_target = None
        if cfg.train_fraction is not None:
            pool = subsample_pool(pool, d["recipe"], cfg.train_fraction, cfg.fraction_subset,
                                  seed=3000 + 100 * seed + k)
            n_target = sum(1 for v in pool if cfg.fraction_subset is None
                           or subset_of_recipe(d["recipe"][v]) == cfg.fraction_subset)
        train_v, val_v = _split_train_val(pool, cfg.training.val_fraction, seed=1000 + k)

        ds = VideoWindowDataset(train_v * cfg.training.crops_per_video, d["videos"],
                                cfg.features_dir, seq_len=cfg.training.seq_len, feat_dim=D,
                                train=True, **win)
        dl = DataLoader(ds, batch_size=min(cfg.training.batch_size, len(ds)), shuffle=True,
                        num_workers=cfg.training.num_workers)

        model = build_model(cfg.model.type, feat_dim=D, n_out=n_out, hidden=cfg.model.hidden,
                            n_layers=cfg.model.n_layers, dropout=cfg.model.dropout,
                            seq_len=cfg.training.seq_len, d_state=cfg.model.d_state,
                            d_conv=cfg.model.d_conv, expand=cfg.model.expand,
                            n_stages=cfg.model.n_stages,
                            protas_app=cfg.model.protas_app).to(device)
        if cfg.init_from:
            ck0 = torch.load(cfg.init_from, map_location=device, weights_only=False)
            if ck0["model_type"] != cfg.model.type or ck0.get("head", "text") != cfg.model.head:
                raise ValueError(f"{cfg.init_from}: {ck0['model_type']}/{ck0.get('head')} differs "
                                 f"from {cfg.model.type}/{cfg.model.head}")
            model.load_state_dict(ck0["state_dict"])

        # optional learned temperature, in log space and without weight decay
        log_scale = None
        groups = [{"params": list(model.parameters()), "weight_decay": cfg.training.weight_decay}]
        if cfg.loss.learn_scale and use_text:
            log_scale = torch.nn.Parameter(torch.tensor(float(np.log(scale)), device=device))
            groups.append({"params": [log_scale], "weight_decay": 0.0})
        opt = torch.optim.AdamW(groups, lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.training.epochs)
        log(f"fold {k + 1}: train {len(train_v)}, val {len(val_v)}, test {len(test_v)} videos")

        best_edit, best_state, no_improve, best_epoch = -1.0, None, 0, 0
        best_scale = scale
        ep = 0
        for ep in range(cfg.training.epochs):
            model.train()
            tot = 0.0
            for x, y, mask in dl:
                x, y, mask = x.to(device), y.to(device), mask.to(device)
                if train_stack is not None:
                    pick = torch.randint(train_stack.shape[0], (train_stack.shape[1],), device=device)
                    t = train_stack[pick, torch.arange(train_stack.shape[1], device=device)]
                else:
                    t = text_head
                sc = log_scale.exp() if log_scale is not None else scale
                if getattr(model, "needs_text", False):
                    model.set_text(t, float(sc))
                logits = head_logits(model(x), t, sc)
                loss = training_loss(logits, y, mask, cls_w, cfg.loss.smooth_lambda)
                # multi-stage models (ProTAS): the loss is applied to every stage and averaged
                extra = getattr(model, "stage_outputs", None)
                if extra and len(extra) > 1:
                    for o in extra[:-1]:
                        loss = loss + training_loss(head_logits(o, t, sc), y, mask, cls_w,
                                                    cfg.loss.smooth_lambda)
                    loss = loss / len(extra)
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item()
            sched.step()

            cur_scale = float(log_scale.exp()) if log_scale is not None else scale
            val = evaluate_videos(model, val_v, d["videos"], cfg.features_dir, text_head,
                                  cur_scale, device, win, cfg.training.seq_len,
                                  {main: decoders[main]})
            v_edit = mean_metrics(val["full"][main])["edit"]
            if v_edit > best_edit:
                best_edit, no_improve, best_epoch = v_edit, 0, ep + 1
                best_scale = cur_scale
                best_state = copy.deepcopy({n: p.detach().cpu() for n, p in model.state_dict().items()})
            elif best_edit > 0:
                # patience only counts once the model segments something: while it predicts only
                # background the validation edit stays at 0
                no_improve += 1
            if (ep + 1) % 10 == 0 or no_improve >= cfg.training.patience:
                log(f"  epoch {ep + 1:3d}  loss {tot / len(dl):.3f}  val edit {v_edit:5.1f} "
                    f"(best {best_edit:5.1f})")
            if no_improve >= cfg.training.patience:
                log(f"  early stop at epoch {ep + 1}")
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        test = {"original": evaluate_videos(model, test_v, d["videos"], cfg.features_dir,
                                            text_head, best_scale, device, win,
                                            cfg.training.seq_len, decoders, cols_of)}
        for name, tv in text_variants.items():
            test[name] = evaluate_videos(model, test_v, d["videos"], cfg.features_dir, tv,
                                         best_scale, device, win, cfg.training.seq_len,
                                         decoders, cols_of)
        for text_name, res in test.items():
            for vocab, per_filter in res.items():
                for filt, per_video in per_filter.items():
                    for v, m in per_video.items():
                        records.append({"fold": k + 1, "video": v, "recipe": d["recipe"][v],
                                        "subset": subset_of(v),
                                        "text": text_name, "vocab": vocab, "filter": filt, **m})
        m = mean_metrics(test["original"]["full"][main])
        log(f"  test ({main}): " + "  ".join(f"{n}={m[n]:5.1f}" for n in m))
        fold_info.append({"fold": k + 1, "n_train": len(train_v), "n_val": len(val_v),
                          "n_test": len(test_v), "best_epoch": best_epoch, "epochs": ep + 1,
                          "best_val_edit": best_edit, "logit_scale": best_scale,
                          **({"n_target_pool": n_target} if n_target is not None else {})})

        # the model of the fold with the best test edit is the one saved (used by LODO)
        if best_ckpt is None or m["edit"] > best_ckpt[0]:
            best_ckpt = (m["edit"], k + 1, best_state, best_scale)

    if cfg.save_checkpoint and best_ckpt is not None:
        _, fold_best, state_best, scale_best = best_ckpt
        save_checkpoint(cfg.save_checkpoint, state_dict=state_best, model_type=cfg.model.type,
                        hidden=cfg.model.hidden, n_layers=cfg.model.n_layers, feat_dim=D,
                        classes=d["classes"], window=win, seq_len=cfg.training.seq_len,
                        logit_scale=scale_best, head=cfg.model.head,
                        inference={"filter": main, "kernel": cfg.inference.kernel},
                        model_kwargs=({"n_stages": cfg.model.n_stages, "use_app": cfg.model.protas_app}
                                      if cfg.model.type == "protas" else
                                      {"d_state": cfg.model.d_state, "d_conv": cfg.model.d_conv,
                                       "expand": cfg.model.expand}
                                      if cfg.model.type == "mamba" else None))
        log(f"saved the model of fold {fold_best} to {cfg.save_checkpoint}")

    return {"kind": "folds", "config": cfg.to_dict(), "classes": d["classes"],
            "main_filter": main, "folds": fold_info,
            "best_fold": best_ckpt[1] if best_ckpt else None,
            "seconds": time.time() - t0, "records": records}
