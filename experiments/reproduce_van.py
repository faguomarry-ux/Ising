"""复现 Wu 等图 2(a) 中周期方格的一个训练点。
Reproduce a Wu et al. Fig. 2(a) training point on a periodic square.
"""
import argparse
import json
import math
import platform
from pathlib import Path

import numpy as np
import torch

from .ising import energy, torus_free_energy
from .wu_models.made import MADE
from .wu_models.pixelcnn import PixelCNN


PRESETS = {
    "made3": (MADE, 3, 4, 1), "made6": (MADE, 6, 2, 1),
    "conv3": (PixelCNN, 3, 64, 6), "conv6": (PixelCNN, 6, 64, 3),
}


def build_model(name, size):
    cls, depth, width, radius = PRESETS[name]
    return cls(L=size, net_depth=depth, net_width=width, half_kernel_size=radius,
               res_block=depth == 6, bias=True, z2=True, x_hat_clip=0,
               epsilon=1e-7, final_conv=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=PRESETS, default="made3")
    p.add_argument("--size", type=int, default=16)
    p.add_argument("--beta", type=float, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--max-step", type=int, default=10000, help="Inclusive last step, matching the author script")
    p.add_argument("--batch", type=int, default=1000)
    p.add_argument("--eval-samples", type=int, default=4000)
    p.add_argument("--anneal", type=float, default=0.998)
    p.add_argument("--checkpoint-every", type=int, default=100)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if (a.size < 2 or not (math.isfinite(a.beta) and a.beta > 0) or
            min(a.batch, a.eval_samples) < 2 or a.max_step < 0 or
            not 0 <= a.anneal < 1 or a.checkpoint_every < 1 or not 0 <= a.seed < 2**32):
        p.error("invalid lattice, temperature, seed or training budget")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable; check nvidia-smi and the installed PyTorch build")
    config = dict(model=a.model, size=a.size, beta=a.beta, seed=a.seed, batch=a.batch,
                  anneal=a.anneal, boundary="periodic", adam_betas=[0.9, 0.999],
                  lr=0.001, clip=1.0, source_commit="e4a9400b17342a78cfc32e70165dd74da2bdfab1")
    a.out.mkdir(parents=True, exist_ok=a.resume)
    ckpt = a.out/"checkpoint.pt"
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    model = build_model(a.model, a.size).to(a.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], betas=tuple(config["adam_betas"]))
    history = []
    segments = []
    start = 0
    if a.resume:
        if not ckpt.is_file():
            p.error("no checkpoint in the specified directory")
        saved = torch.load(ckpt, map_location="cpu", weights_only=True)
        if saved["config"] != config:
            p.error("checkpoint physics/model/training settings do not match")
        start = saved["step"] + 1
        if a.max_step < start-1:
            p.error("requested last step precedes the checkpoint")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history, segments = saved["history"], saved["segments"]
        if segments[-1]["device"] == a.device:
            if a.device == "cuda":
                torch.cuda.set_rng_state(saved["rng"])
            else:
                torch.set_rng_state(saved["rng"])
        else:
            torch.manual_seed(a.seed+start)
    segments.append(dict(start=start, device=a.device, platform=platform.platform(),
                         torch=str(torch.__version__), cuda=torch.version.cuda,
                         gpu=torch.cuda.get_device_name() if a.device == "cuda" else None))
    metadata = dict(config, max_step=a.max_step, eval_samples=a.eval_samples, segments=segments)
    (a.out/"config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    shape = (a.size, a.size)
    for step in range(start, a.max_step+1):
        with torch.no_grad():
            spins, _ = model.sample(a.batch)
            h = energy(spins, shape, "periodic")
        logq = model.log_prob(spins)
        current_beta = a.beta*(1-a.anneal**step)
        loss = logq.detach() + current_beta*h
        optimizer.zero_grad(set_to_none=True)
        ((loss-loss.mean())*logq).mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["clip"])
        optimizer.step()
        history.append((step, current_beta, loss.mean().item()/(a.beta*a.size**2)))
        if step % a.checkpoint_every == 0 or step == a.max_step:
            tmp = ckpt.with_suffix(".tmp")
            rng = torch.cuda.get_rng_state() if a.device == "cuda" else torch.get_rng_state()
            torch.save(dict(config=config, model=model.state_dict(), optimizer=optimizer.state_dict(),
                            step=step, history=history, rng=rng, segments=segments), tmp)
            tmp.replace(ckpt)
            print(f"step={step}/{a.max_step} beta_train={current_beta:.6g} checkpoint={ckpt.name}", flush=True)
    exact = torus_free_energy(a.size, a.beta)
    estimates = []
    model.eval()
    with torch.no_grad():
        for offset in range(0, a.eval_samples, a.batch):
            spins, _ = model.sample(min(a.batch, a.eval_samples-offset))
            value = energy(spins, shape, "periodic") + model.log_prob(spins)/a.beta
            estimates.append(value.double().cpu().numpy()/a.size**2)
    estimates = np.concatenate(estimates)
    series = np.asarray(history)
    np.savez_compressed(a.out/"samples.npz", training=series, evaluation_f=estimates)
    result = dict(f_exact=exact, f=float(estimates.mean()), se=float(estimates.std(ddof=1)/np.sqrt(len(estimates))),
                  relative_error=float(abs(estimates.mean()-exact)/abs(exact)),
                  lowest_training_mean_100=float(np.convolve(series[:, 2], np.ones(100)/100, "valid").min())
                  if len(series) >= 100 else None)
    (a.out/"result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
