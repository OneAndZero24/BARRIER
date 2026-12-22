"""sd env smoke test: SD v1.4 via the repo's CompVis ldm path (DDIM 10 steps, 2x512),
the eval path (eval-scripts/generate-images.py from .ckpt, 10 steps), NudeNet, torchmetrics FID-2048 on GPU."""
import os, sys, time, glob, importlib, csv
ROOT = os.environ.get("BARRIER_ROOT", "/net/tscratch/people/plgmiksa/BARRIER")
SD = os.path.join(ROOT, "SD")
sys.path[:0] = [os.path.join(SD, "train-scripts"), os.path.join(SD, "eval-scripts"), SD, ROOT]
os.chdir(SD)
import setup_cache  # noqa: repo convention
import numpy as np, torch
from PIL import Image
CKPT = os.environ.get("SD_CKPT", os.path.join(os.environ["SCRATCH"], "assets/sd/sd-v1-4-full-ema.ckpt"))
OUT = os.path.join(os.environ["SCRATCH"], "smoke", "sd"); os.makedirs(OUT, exist_ok=True)
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.get_device_name(0))
for m in ["pytorch_lightning", "torchmetrics", "diffusers", "transformers", "huggingface_hub", "tokenizers",
          "omegaconf", "kornia", "einops", "taming", "clip", "lpips", "nudenet", "onnxruntime", "torch_fidelity",
          "accelerate", "datasets", "numpy"]:
    try:
        mod = importlib.import_module(m); print(f"  {m:18s} {getattr(mod, '__version__', 'ok')}")
    except Exception as e:
        print(f"  {m:18s} IMPORT FAIL: {e!r}")
dev = "cuda"

# --- (1) training-side path: ldm LatentDiffusion + DDIMSampler (as intact_unlearn.py) ---
t0 = time.time()
from intact_unlearn import load_model_from_config, sample_model  # also imports InTAct, barrier_plugin, convertModels
from ldm.models.diffusion.ddim import DDIMSampler
model = load_model_from_config("configs/stable-diffusion/v1-intact.yaml", CKPT, dev)
print(f"ldm model loaded in {time.time()-t0:.1f}s")
sampler = DDIMSampler(model)
torch.manual_seed(0)
with torch.no_grad():
    c = model.get_learned_conditioning(2 * ["a photo of a church"])
    t0 = time.time()
    z = sample_model(model, sampler, c, 512, 512, 10, 7.5, 0.0, n_samples=2, verbose=False)
    x = model.decode_first_stage(z)
x = ((x.clamp(-1, 1) + 1) / 2 * 255).permute(0, 2, 3, 1).byte().cpu().numpy()
ldm_paths = []
for i, a in enumerate(x):
    p = os.path.join(OUT, f"ldm_{i}.png"); Image.fromarray(a).save(p); ldm_paths.append(p)
print(f"ldm DDIM-10 2x512 sampled in {time.time()-t0:.1f}s, img mean={x.mean():.1f} std={x.std():.1f}")
del model, sampler; torch.cuda.empty_cache()

# --- (2) evaluation-side path: eval-scripts/generate-images.py (diffusers 0.14, .ckpt -> diffusers convert) ---
gen = importlib.import_module("generate-images")
pcsv = os.path.join(OUT, "prompts.csv")
with open(pcsv, "w", newline="") as f:
    w = csv.writer(f); w.writerow(["case_number", "prompt", "evaluation_seed"]); w.writerow([0, "Image of tench", 4889])
t0 = time.time()
gen.generate_images(model_name="", prompts_path=pcsv, save_path=os.path.join(OUT, "gen"), device="cuda:0",
                    ddim_steps=10, num_samples=2, base_model_path=CKPT,
                    base_config_path="configs/stable-diffusion/v1-intact.yaml", image_size=512)
gen_paths = sorted(glob.glob(os.path.join(OUT, "gen", "**", "*.png"), recursive=True))
print(f"generate-images: {len(gen_paths)} images in {time.time()-t0:.1f}s:", gen_paths)
torch.cuda.empty_cache()

# --- (3) NudeNet via the repo function ---
import pipeline as sdp
ua, extra = sdp.compute_nudenet_i2p(OUT, threshold=0.6, detailed=True)
print("NudeNet compute_nudenet_i2p:", ua, {k: v for k, v in extra.items() if k.startswith("nudenet/total") or k == "nudenet/Total"})
from nudenet import NudeDetector
print("NudeDetector raw:", NudeDetector().detect(gen_paths[0] if gen_paths else ldm_paths[0]))

# --- (4) torchmetrics FID (2048) on GPU, tiny batches ---
from torchmetrics.image.fid import FrechetInceptionDistance
fid = FrechetInceptionDistance(feature=2048).to(dev)
imgs = torch.from_numpy(np.stack([np.array(Image.open(p).convert("RGB")) for p in ldm_paths + gen_paths])).permute(0, 3, 1, 2).to(dev)
rnd = torch.randint(0, 256, (4, 3, 512, 512), dtype=torch.uint8, device=dev)
fid.update(rnd, real=True); fid.update(imgs, real=False)
print("torchmetrics FID-2048 (tiny, meaningless value):", float(fid.compute()), "device", fid.device)
fid64 = sdp.compute_fid_sd if hasattr(sdp, "compute_fid_sd") else None
print("SMOKE_SD_OK" if len(gen_paths) == 2 else "SMOKE_SD_FAIL")
