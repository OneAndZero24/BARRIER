"""ddpm env smoke test: DDPM.pth -> Conditional_Model, 20-step generalized sampling,
TF evaluator on GPU (in-process after torch + via compute_fid_full.py), resnet34 import."""
import os, sys, time, subprocess, shutil
ROOT = os.environ.get("BARRIER_ROOT", "/net/tscratch/people/plgmiksa/BARRIER")
DD = os.path.join(ROOT, "DDPM")
sys.path[:0] = [DD, ROOT]
os.chdir(DD)
import numpy as np, torch, yaml, torchvision
from PIL import Image
print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(),
      "avail", torch.cuda.is_available(), torch.cuda.get_device_name(0))
from functions import dict2namespace
from models.diffusion import Conditional_Model
from runners.diffusion import get_beta_schedule
from functions.denoising import generalized_steps_conditional

cfg = dict2namespace(yaml.safe_load(open("configs/cifar10_intact.yml")))
dev = torch.device("cuda")
model = torch.nn.DataParallel(Conditional_Model(cfg).to(dev))
states = torch.load(os.path.join(ROOT, "DDPM.pth"), map_location=dev)
print("ckpt type", type(states).__name__, "len", len(states) if hasattr(states, "__len__") else "-")
model.load_state_dict(states[0], strict=True)
model.eval()
betas = torch.from_numpy(get_beta_schedule(cfg.diffusion.beta_schedule, beta_start=cfg.diffusion.beta_start,
        beta_end=cfg.diffusion.beta_end, num_diffusion_timesteps=cfg.diffusion.num_diffusion_timesteps)).float().to(dev)
torch.manual_seed(0)
n = 16
x = torch.randn(n, 3, 32, 32, device=dev)
c = (torch.arange(n, device=dev) % 10)
seq = range(0, 1000, 50)  # 20 steps
t0 = time.time()
xs, _ = generalized_steps_conditional(x, c, seq, model, betas, 3.0, eta=0.0)
img = ((xs[-1].clamp(-1, 1) + 1) / 2)
print(f"sampled {tuple(img.shape)} in {time.time()-t0:.1f}s, mean={img.mean():.3f} std={img.std():.3f}")
out = os.path.join(os.environ["SCRATCH"], "smoke", "ddpm"); os.makedirs(out, exist_ok=True)
torchvision.utils.save_image(img, os.path.join(out, "grid16.png"), nrow=4)

from torchvision.models import resnet34, resnet18
r = resnet34(num_classes=10).to(dev); print("resnet34 ok", r(torch.randn(2, 3, 32, 32, device=dev)).shape)
resnet18(num_classes=10)

# random PNG folders
rng = np.random.default_rng(0)
for name in ("ref", "sample"):
    d = os.path.join(out, name); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    for i in range(64):
        Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(os.path.join(d, f"{i}.png"))

# TF in the same process as torch (pipeline-style)
import tensorflow as tf2
print("tensorflow", tf2.__version__, "built_with_cuda", tf2.test.is_built_with_cuda(),
      "build_info", {k: v for k, v in tf2.sysconfig.get_build_info().items() if "version" in k})
gpus = tf2.config.list_physical_devices("GPU")
print("TF GPUs:", gpus)
assert gpus, "TensorFlow does not see the GPU"
tfwd = os.path.join(os.environ["SCRATCH"], "assets", "tf_fid"); os.makedirs(tfwd, exist_ok=True)
os.chdir(tfwd)  # evaluator caches classify_image_graph_def.pb in CWD
import tensorflow.compat.v1 as tf
from evaluator import Evaluator, read_images_folder
config = tf.ConfigProto(allow_soft_placement=True, log_device_placement=False)
config.gpu_options.allow_growth = True
sess = tf.Session(config=config)
ev = Evaluator(sess); ev.warmup()
t0 = time.time()
ra = ev.read_activations(read_images_folder(os.path.join(out, "ref")))
sa = ev.read_activations(read_images_folder(os.path.join(out, "sample")))
rs, _ = ev.read_statistics(ra); ss, _ = ev.read_statistics(sa)
print(f"in-process TF FID(random vs random)={ss.frechet_distance(rs):.3f} ({time.time()-t0:.1f}s)")
sess.close()
# CLI entrypoint as used in the repo
r = subprocess.run([sys.executable, os.path.join(DD, "compute_fid_full.py"), "--ref_dir", os.path.join(out, "ref"),
                    "--sample_dir", os.path.join(out, "sample")], cwd=tfwd, capture_output=True, text=True)
print(r.stdout[-800:]); print("compute_fid_full rc", r.returncode)
if r.returncode: print(r.stderr[-3000:])
print("SMOKE_DDPM_OK" if r.returncode == 0 else "SMOKE_DDPM_FAIL")
