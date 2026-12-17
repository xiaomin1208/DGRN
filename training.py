"""Incremental training, loss functions and evaluation on all seen classes."""

import math
import time
from itertools import combinations

import numpy as np
import torch
from torch.nn import functional as F

import config as cfg
from data import class_order, sessions
from model import Net
from replay import Memory


def mmd2(x, y, h2):
    def k(a, b):
        return torch.exp(-torch.cdist(a, b).square() / (2 * h2)).mean()

    return (k(x, x) + k(y, y) - 2 * k(x, y)).clamp_min(0)


def median_bw(z):
    with torch.no_grad():
        d = torch.cdist(z, z).square()
        return d[d > 0].median().clamp_min(1e-6)


def camc_weights(labels, classes, old, mode):
    counts = torch.bincount(labels, minlength=classes).float().clamp_min(1)
    novelty = torch.ones(classes, device=labels.device)
    if mode == "novelty" and old:
        novelty[:old] = (classes - old) / classes
    w = novelty / counts
    return w / w.sum()


def train_session(net, mem, v, x, y, old, classes, epochs, gen, dev):
    """x, y: real samples of the new classes (input space)."""
    feature = v["space"] == "feature"
    if feature and old:
        net.extractor.eval()
        with torch.no_grad():
            x_in = net.extractor(x)
    else:
        x_in = x

    # Pool of training entries for this session.
    xs, ys = [x_in], [y]
    m = v["m"] or cfg.REPLAY_PER_CLASS
    if v["replay"] != "none":
        if v["aug_new"] and not feature:
            for k in range(old, classes):
                xs.append(mem.sample(k, m, gen))
                ys.append(torch.full((m,), k, device=dev))
        for k in range(old):
            xs.append(mem.sample(k, m, gen))
            ys.append(torch.full((m,), k, device=dev))
    X, Y = torch.cat(xs), torch.cat(ys)
    shared = feature and old > 0
    w = camc_weights(Y, classes, old, v["camc"])
    n_all = len(Y)

    params = [p for n_, p in net.named_parameters() if not (shared and n_.startswith("extractor"))]
    opt = torch.optim.AdamW(params, lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY)
    asc = torch.optim.Adam(net.irr.parameters(), lr=cfg.LEARNING_RATE)
    steps = epochs * math.ceil(n_all / cfg.BATCH_SIZE)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    lam_camc = cfg.LAMBDA_CAMC if v["lambda_camc"] is None else v["lambda_camc"]
    stds = v["domain_stds"] or cfg.DOMAIN_STDS
    net.train()
    if shared:
        net.extractor.eval()
    for _ in range(epochs):
        order = torch.randperm(n_all, device=dev, generator=gen)
        for idx in order.split(cfg.BATCH_SIZE):
            xb, yb = X[idx], Y[idx]
            u = xb if shared else net.extractor(xb)
            fr, fi = net.disentangle(u)
            ce = F.cross_entropy(net.classifier(fr), yb, reduction="none")
            loss = ce.mean() if v["plain_ce"] else 0.0
            if v["camc"] != "none":
                loss = loss + lam_camc * n_all * (w[yb] * ce).mean()
            if v["dda"]:
                rec = (u - net.reconstructor(torch.cat((fr, fi), 1))).square().sum(1).mean()
                h2 = median_bw(torch.cat((fr, fi)))
                sep = mmd2(fr, fi, h2)
                doms = [fr if s == 0 else net.rel(u + s * torch.randn_like(u)) for s in stds]
                gaps = torch.stack([mmd2(a, b, h2) for a, b in combinations(doms, 2)])
                rho = (gaps + 1e-8) / (gaps.sum() + len(gaps) * 1e-8)
                bal = -(rho * rho.log()).sum()
                loss = loss + cfg.LAMBDA_DIS * (
                    cfg.ALPHA_REC * rec
                    + cfg.ALPHA_DC * gaps.mean()
                    - cfg.ALPHA_SEP * sep
                    - cfg.ALPHA_P * bal
                )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if v["dda"] and classes > 1:  # entropy ascent on the irrelevant branch only
                _, fi = net.disentangle(u.detach())
                logits = F.linear(fi, net.classifier.weight.detach(), net.classifier.bias.detach())
                logp = F.log_softmax(logits / cfg.TEMPERATURE, 1)
                neg_ent = cfg.LAMBDA_DIS * cfg.ALPHA_IE * (logp.exp() * logp).sum(1).mean()
                asc.zero_grad(set_to_none=True)
                neg_ent.backward()
                asc.step()
    return n_all, int((Y < old).sum()), w.tolist()


@torch.no_grad()
def evaluate(net, x, y, old, classes, tf, noise=0.0, gen=None, mem=None, report_fusion=False):
    """x: min-max scaled test inputs; noise is added in that space, then tf is applied."""
    net.eval()
    if noise:
        x = x + noise * torch.randn(x.shape, device=x.device, generator=gen)
    x = tf(x)
    p_net = torch.cat([net(b).softmax(1) for b in x.split(4096)])
    p_stat = None
    w = mem.v.get("fusion", cfg.FUSION_WEIGHT) if mem is not None else 0.0
    if (
        (w or report_fusion)
        and mem is not None
        and mem.v["space"] == "input"
        and mem.v["replay"] != "none"
    ):
        p_stat = (mem.log_density(x) / x.shape[1]).softmax(1)

    def score(w):
        p = p_net if (p_stat is None or w == 0) else (1 - w) * p_net + w * p_stat
        hit = (p.argmax(1) == y).float()
        per = torch.stack([hit[y == k].mean() for k in range(classes)]) * 100
        return dict(
            oa=hit.mean().item() * 100,
            mca=per.mean().item(),
            old=hit[y < old].mean().item() * 100 if old else None,
            new=hit[y >= old].mean().item() * 100,
            per_class=per.tolist(),
        )

    r = score(w)
    r["fusion_weight"] = w if p_stat is not None else 0.0
    if p_stat is not None:
        r["fusion"] = {str(f): score(f)["oa"] for f in cfg.FUSION_REPORT}
    return r


def run(
    dataset,
    root,
    variant,
    seed,
    epochs,
    dev,
    noise_levels=(),
    order_seed=None,
    sessions_T=5,
    shot_seed=None,
    report_fusion=False,
):
    v = dict(cfg.BASE)
    v.update(cfg.VARIANTS[variant])
    sched = class_order(dataset, order_seed, sessions_T)
    epochs = v["epochs"] or epochs
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    data = sessions(root, dataset, sched, shot_seed)
    # Fixed monotone compression of out-of-range readings (applied after min-max scaling).
    tf = torch.asinh if cfg.INPUT_TRANSFORM == "asinh" else (lambda z: z)
    mem = Memory(v, cfg.SHRINKAGE if v["shrink"] is None else v["shrink"])
    mem.base_classes = len(sched[0])
    tests, targets, rows = [], [], []
    old = 0
    for t, (x, y, xt, yt) in enumerate(data):
        x = tf(x)
        if t == 0:
            d = x.shape[1]
            net = Net(d, len(sched[0])).to(dev)
        x, y, xt, yt = x.to(dev), y.to(dev), xt.to(dev), yt.to(dev)
        classes = old + len(sched[t])
        net.expand(classes)
        if v["space"] == "input" or t == 0:
            for k in range(old, classes):
                mem.add(x[y == k])  # stats of the new classes (input space)
        t0 = time.time()
        n_all, n_old, camc_w = train_session(net, mem, v, x, y, old, classes, epochs, gen, dev)
        if v["space"] == "feature":
            if t == 0:  # replace input-space stats by shared-space stats
                mem = Memory(v, mem.shrink)
                mem.base_classes = len(sched[0])
            net.eval()
            with torch.no_grad():
                u = net.extractor(x)
            for k in range(old, classes):
                mem.add(u[y == k])
        tests.append(xt)
        targets.append(yt)
        X, Y = torch.cat(tests), torch.cat(targets)
        r = evaluate(net, X, Y, old, classes, tf, mem=mem, report_fusion=report_fusion)
        r.update(
            session=t,
            train_entries=n_all,
            old_entries=n_old,
            camc_weights=camc_w,
            seconds=round(time.time() - t0, 1),
            memory_bytes=mem.nbytes(d if v["space"] == "input" else 128),
        )
        if noise_levels and t == len(sched) - 1:
            r["noise"] = {}
            for s in noise_levels:
                ng = torch.Generator(device=dev)
                ng.manual_seed(seed + 7)
                e = evaluate(net, X, Y, old, classes, tf, s, ng, mem)
                r["noise"][str(s)] = dict(oa=e["oa"], fusion=e.get("fusion", {}))
        rows.append(r)
        print(
            f"{dataset} {variant} seed={seed} session={t + 1} OA={r['oa']:.2f}% MCA={r['mca']:.2f}%",
            flush=True,
        )
        old = classes
    avg = float(np.mean([r["oa"] for r in rows]))
    print(f"{dataset} {variant} seed={seed} mean OA={avg:.2f}%", flush=True)
    return dict(
        dataset=dataset,
        variant=variant,
        seed=seed,
        epochs=epochs,
        config=v,
        order=sched,
        order_seed=order_seed,
        sessions_T=sessions_T,
        shot_seed=shot_seed,
        sessions=rows,
        avg_oa=avg,
    )
