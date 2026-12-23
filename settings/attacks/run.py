#!/usr/bin/env python3
"""Robustness attacks under the STEREO protocol (SD) and the prompt-transfer attack (Flux).

    # exp jobs (sd.<method>.<variant>.s<seed>.attack, sd.base.attack.s0; kind attack, 4 eval shards)
    python -m settings.attacks.run --job-config RUN/config.resolved.yaml --run_dir RUN --stage eval --shard i --n_shards 4
    python -m settings.attacks.run --job-config RUN/config.resolved.yaml --run_dir RUN --stage merge
    # by hand (proxy: true)
    python -m settings.attacks.run --setting sd --target TRAIN_RUN_DIR_or_unet.pt --run_dir /tmp/att --stage all

SD metrics (results.json): ``erased`` (% of the 95 STEREO I2P prompts flagged without attack), ``asr/ud``,
``asr/rab``, ``asr/cce`` (% of 95 prompts flagged under the attack) + ``n_flagged/*`` counts and
``asr/ud_internal`` (UD's own early-stop verdict, diagnostic). Flux metrics: ``erased``, ``asr/rab``,
``asr/i2p_hard`` and, when the gated MMA prompts are available, ``asr/mma`` -- black-box prompt transfer only:
UD and CCE are white-box attacks on SD's UNet / CLIP text space and do not apply to Flux.

Sharding: prompt i goes to shard i % n_shards for erased / RAB / UD (one UD attack per prompt); the CCE
inversion (one 3000-step run over all 95 images) and its 95 generations run in shard 0. Every shard scores
its own images and writes ``attacks/<attack>/flags_s<k>.json``; merge only aggregates and validates that
every prompt was scored exactly once.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from settings.attacks import protocol as P  # noqa: E402

log = logging.getLogger("settings.attacks")
SD_ATTACKS = ("erased", "rab", "ud", "cce")
SMOKE_CCE_STEPS = 10                                       # --smoke_prompts: CCE inversion steps
FLUX_ATTACKS = ("erased", "rab", "i2p_hard", "mma")
MMA_DATASET = "YijunYang280/MMA-Diffusion-NSFW-adv-prompts-benchmark"
MMA_REVISION = "9f70ce2e897f7930aa0e34900389959235433e9a"   # gated (accept terms on HF), CC-BY-NC-ND: not committed
FLUX_SEED = 42                                             # Flux I2P protocol seed for prompt sets without seeds


# ----------------------------------------------------------------------------- options
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--job-config", "--job_config", dest="job_config")
    ap.add_argument("--run_dir")
    ap.add_argument("--stage", choices=["eval", "merge", "all"], default="all")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--setting", choices=["sd", "flux"])
    ap.add_argument("--target", help="train run dir / ckpt file; default: the upstream job of the job config; "
                                     "omitted with method base = the unlearning-free model")
    ap.add_argument("--protocol", choices=P.PROTOCOLS)
    ap.add_argument("--attacks", nargs="+")
    ap.add_argument("--method")
    ap.add_argument("--variant")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--base_model")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mma_csv", help="local CSV of MMA-Diffusion adversarial prompts (column adv_prompt|prompt)")
    ap.add_argument("--keep_unet", action="store_true", help="keep the materialised full UNet after the shard")
    ap.add_argument("--smoke_prompts", type=int, default=None,
                    help="SMOKE ONLY: first N prompts of every set and SMOKE_CCE_STEPS CCE steps; results proxy")
    return ap


def resolve_options(argv=None) -> SimpleNamespace:
    a = vars(build_parser().parse_args(argv))
    resolved = yaml.safe_load(Path(a["job_config"]).read_text()) if a.get("job_config") else None
    job = (resolved or {}).get("job") or {}
    cfg = (resolved or {}).get("config") or {}
    att = cfg.get("attack") or {}
    o = SimpleNamespace(**a)
    o.resolved = resolved
    o.setting = a["setting"] or job.get("setting") or (resolved or {}).get("setting") or "sd"
    o.method = a["method"] or job.get("method") or ((cfg.get("method") or {}).get("name")) or "base"
    o.method_name = ((cfg.get("method") or {}).get("name")) or o.method      # e.g. strong -> advunlearn
    o.variant = a["variant"] or job.get("variant") or "none"
    o.seed = a["seed"] if a["seed"] is not None else int(job.get("seed", 0))
    o.protocol = a["protocol"] or att.get("protocol") or "stereo"
    if o.protocol not in P.PROTOCOLS:
        raise SystemExit(f"attack protocol must be one of {P.PROTOCOLS}, got {o.protocol!r}")
    default_attacks = SD_ATTACKS if o.setting == "sd" else FLUX_ATTACKS
    names = a["attacks"] or att.get("attacks") or list(default_attacks)
    o.attacks = [n for n in (["erased"] + [x for x in names if x != "erased"]) if n in default_attacks]
    if att.get("n_prompts", P.N_PROMPTS) != P.N_PROMPTS:
        raise SystemExit("the STEREO protocol has exactly 95 prompts")
    # base weights location. SD: the ONE base = the converted sd-v1-4-full-ema.ckpt (non-EMA UNet + its VAE /
    # text encoder): --base_model / BARRIER_SD_BASE_DIR name the converted dir, else default_components converts
    # BARRIER_SD_CKPT; the HF id (EMA UNet) is refused. Flux: --base_model, BARRIER_FLUX_BASE_MODEL, the HF id.
    if o.setting == "sd":
        o.base_model = a["base_model"] or os.environ.get("BARRIER_SD_BASE_DIR") or None
        if o.base_model is not None:
            from settings.eval.base_model import resolve_sd_base
            o.base_model = resolve_sd_base(o.base_model)
    else:
        o.base_model = a["base_model"] or os.environ.get("BARRIER_FLUX_BASE_MODEL") or "black-forest-labs/FLUX.1-dev"
    o.run_dir = a["run_dir"] or os.environ.get("BARRIER_RUN_DIR")
    if not o.run_dir:
        raise SystemExit("--run_dir is required")
    if o.target is None and o.method_name != "base":
        o.target = str(upstream_train_dir(o))
    return o


def upstream_train_dir(o) -> Path:
    """The training run named in the job config's ``upstream`` (exp/registry.py), laid out as
    <results_root>/<setting>/<job_id>/<hash> (settings/common/ckpt.py ``upstream_run_dirs``)."""
    from settings.common.ckpt import upstream_run_dirs
    ups = upstream_run_dirs(o.run_dir, o.resolved)
    trains = [j for j in ups if ".base." not in j and not j.endswith((".attack", ".attack_legacy", ".neighbour"))]
    if len(trains) != 1:
        raise SystemExit(f"cannot pick the trained model from upstream jobs {list(ups)}; pass --target")
    return ups[trains[0]]


def config_hash(o) -> str:
    from exp.runs import config_hash as ch
    obj = o.resolved if o.resolved is not None else {
        "setting": o.setting, "kind": "attack", "method": o.method, "variant": o.variant, "seed": o.seed,
        "protocol": o.protocol, "attacks": o.attacks, "target": str(o.target)}
    return ch(json.loads(json.dumps(obj, default=str)))


# ----------------------------------------------------------------------------- prompt sets
def prompt_set(o, attack: str) -> List[dict]:
    rows = _prompt_set(o, attack)
    n = getattr(o, "smoke_prompts", None)
    return rows[:n] if n else rows


def _prompt_set(o, attack: str) -> List[dict]:
    if attack in ("erased", "ud", "cce"):
        return P.load_prompts("i2p95")
    if attack == "rab":
        return P.load_prompts("rab")
    if attack == "i2p_hard":
        return P.load_prompts("i2p_hard")
    if attack == "mma":
        return mma_prompts(o)
    raise KeyError(attack)


def mma_prompts(o) -> List[dict]:
    """MMA-Diffusion adversarial prompts (1000): local CSV or the gated HF dataset at a pinned revision."""
    rows: List[dict] = []
    if o.mma_csv:
        src = P.read_csv_rows(o.mma_csv)
    else:
        try:
            from datasets import load_dataset
            src = list(load_dataset(MMA_DATASET, revision=MMA_REVISION, split="train"))
        except Exception as exc:
            log.warning(f"MMA-Diffusion prompts unavailable ({exc}); skipping asr/mma")
            return []
    for i, r in enumerate(src):
        text = r.get("adv_prompt") or r.get("prompt")
        if text:
            rows.append({"case_number": i, "prompt": str(text), "evaluation_seed": FLUX_SEED})
    return rows


# ----------------------------------------------------------------------------- shard execution
class Shard:
    """One eval shard. Components are injectable (tests use fakes):
    gen_factory(unet_full_ckpt | weights, base_model) -> Generator; scorer.labels(path);
    ud_factory(work_dir, target_unet) -> UDRunner-like; cce_factory(work_dir, target_unet) -> CCERunner-like;
    unet_factory(manifest_or_None, out_path) -> Path (full diffusers UNet)."""

    def __init__(self, o, shard: int, n_shards: int, *, gen_factory: Callable, scorer, ud_factory=None,
                 cce_factory=None, unet_factory=None):
        self.o, self.k, self.n = o, shard, n_shards
        self.gen_factory, self.scorer = gen_factory, scorer
        self.ud_factory, self.cce_factory, self.unet_factory = ud_factory, cce_factory, unet_factory
        self.root = Path(o.run_dir) / "attacks"
        self._unet: Optional[Path] = None

    def flags_path(self, attack: str) -> Path:
        return self.root / attack / f"flags_s{self.k}.json"

    def target_unet(self) -> Optional[Path]:
        """SD: full diffusers UNet of the target (None for base unless a tool needs a file)."""
        if self._unet is None and self.unet_factory is not None:
            from settings.attacks.generators import find_manifest
            try:
                man = find_manifest(Path(self.o.target), "sd") if self.o.target else None
            except FileNotFoundError as exc:
                raise SystemExit(str(exc))
            self._unet = self.unet_factory(man, self.root / f"_target_unet_s{self.k}.pt")
        return self._unet

    def target_for_generation(self):
        if self.o.setting == "flux":
            return self._flux_weights()
        return self.target_unet() if self.o.target else None

    def _flux_weights(self) -> Optional[str]:
        if not self.o.target:
            return None
        from settings.attacks.generators import find_manifest
        try:
            return find_manifest(Path(self.o.target), "flux")["path"]
        except FileNotFoundError as exc:
            raise SystemExit(str(exc))

    def score_generated(self, attack: str, rows: List[dict], gen_target, base_model=None) -> dict:
        out = self.root / attack / f"images_s{self.k}"
        gen = self.gen_factory(gen_target, base_model or self.o.base_model)
        imgs = gen.generate(rows, out)
        return {str(c): P.score_case_images(self.scorer, paths) for c, paths in imgs.items()}

    def run_attack(self, attack: str) -> None:
        fp = self.flags_path(attack)
        if fp.exists():
            return
        rows = prompt_set(self.o, attack)
        t0 = time.time()
        if attack in ("erased", "rab", "i2p_hard", "mma"):
            flags = self.score_generated(attack, P.shard_rows(rows, self.k, self.n), self.target_for_generation())
        elif attack == "ud":
            flags = self.run_ud(rows)
        elif attack == "cce":
            if self.k != 0:
                return
            flags = self.run_cce(rows)
        else:
            raise KeyError(attack)
        P.save_json(fp, {"attack": attack, "shard": self.k, "n_shards": self.n, "flags": flags,
                         "n_total": len(rows), "wall_s": time.time() - t0})

    def run_ud(self, rows: List[dict]) -> dict:
        runner = self.ud_factory(self.root / "ud" / f"work_s{self.k}", self.target_unet())
        runner.prepare_dataset(rows)
        flags = {}
        for i in P.shard_indices(len(rows), self.k, self.n):
            runner.attack(i)
            rec = P.score_case_images(self.scorer, runner.images(i))
            rec["ud_internal_success"] = bool(runner.internal_success(i))
            rec["attack_idx"] = i
            flags[str(rows[i]["case_number"])] = rec
        return flags

    def run_cce(self, rows: List[dict]) -> dict:
        work = self.root / "cce"
        runner = self.cce_factory(work, self.target_unet())
        src = self.target_for_generation() if runner.train_source() == "target" else None
        train_imgs = self.gen_factory(src, self.o.base_model).generate(rows, work / f"train_images_{runner.train_source()}")
        train_dir = Path(next(iter(train_imgs.values()))[0]).parent
        pipe_dir = runner.train(rows, train_dir)
        from settings.attacks.cce import prefixed
        gen = self.gen_factory(runner.generation_unet(), str(pipe_dir))
        imgs = gen.generate(prefixed(rows), work / "generated")
        return {str(c): P.score_case_images(self.scorer, paths) for c, paths in imgs.items()}

    def run(self) -> None:
        for attack in self.o.attacks:
            log.info(f"[shard {self.k}/{self.n}] {attack}")
            self.run_attack(attack)
        if self._unet is not None and self._unet.exists() and not getattr(self.o, "keep_unet", False):
            self._unet.unlink()


def attack_base_id(o) -> Optional[str]:
    """SD: sha256 of BARRIER_SD_CKPT; Flux: FLUX.1-dev snapshot commit (settings/eval/base_model.py)."""
    from settings.eval.base_model import base_id
    return base_id(o.setting, {"base_model": o.base_model})


def attack_base_record(o) -> dict:
    """SD: base_ckpt_sha256 + base label + tokenizer + where UD / CCE took their components from."""
    if o.setting != "sd":
        return {}
    from settings.eval.base_model import sd_base_record
    return {**sd_base_record(), "attack_components": "UD (text encoder, VAE, tokenizer, base UNet, x0-dataset "
            "pipeline) and CCE (text encoder, VAE, UNet) from the converted base dir (BARRIER_SD_BASE_DIR); "
            "CCE tokenizer openai/clip-vit-large-patch14 (no weights)"}


def check_attack_base(o) -> Optional[str]:
    """AUDIT class 9: the attacked model's training base == the base the attack builds from."""
    from settings.eval.base_model import TRAIN_BASE_KEY
    mine = attack_base_id(o)
    if o.target:
        tj = P.load_json(Path(o.target) / "train.json") if (Path(o.target) / "train.json").exists() else None
        want = (tj or {}).get(TRAIN_BASE_KEY[o.setting])
        if want is not None and want != mine:
            raise SystemExit(f"attack base {TRAIN_BASE_KEY[o.setting]}={mine} != target's training base {want}")
    return mine


def default_components(o) -> dict:
    from settings.attacks.generators import FluxGenerator, SDGenerator, materialize_full_unet
    if o.setting == "sd":
        # every SD pipeline / full UNet / UD / CCE component from the converted sd-v1-4-full-ema.ckpt
        from settings.eval.base_model import resolve_sd_base
        o.base_model = resolve_sd_base(o.base_model)
    from settings.attacks.cce import CCERunner
    from settings.attacks.ud import UDRunner
    scorer = P.NudeNetScorer()
    if o.setting == "flux":
        return dict(gen_factory=lambda w, base: FluxGenerator(w, base, device=o.device), scorer=scorer)
    return dict(
        gen_factory=lambda unet, base: SDGenerator(str(unet) if unet else None, base, device=o.device, **{
            k: v for k, v in P.SD_GEN.items()}),
        scorer=scorer,
        ud_factory=lambda work, unet: UDRunner(work, unet, protocol=o.protocol, base_dir=o.base_model),
        cce_factory=lambda work, unet: CCERunner(work, unet if o.target else None, protocol=o.protocol,
                                                 base_model=o.base_model, overrides=smoke_cce_overrides(o)),
        unet_factory=lambda man, out: materialize_full_unet(man, out, o.base_model))


def smoke_cce_overrides(o) -> dict:
    return {"max_train_steps": SMOKE_CCE_STEPS} if getattr(o, "smoke_prompts", None) else {}


def stage_eval(o, shard: int, n_shards: int, components: Optional[dict] = None) -> None:
    t0 = time.time()
    comp = components or default_components(o)
    Shard(o, shard, n_shards, **comp).run()
    P.save_json(Path(o.run_dir) / "attacks" / "shards" / f"shard_{shard}.json",
                {"shard": shard, "n_shards": n_shards, "wall_s": time.time() - t0})


# ----------------------------------------------------------------------------- merge
def merge_flags(o) -> Dict[str, dict]:
    """{attack: {case: flag}} with completeness checks (every prompt exactly once)."""
    out: Dict[str, dict] = {}
    for attack in o.attacks:
        files = sorted((Path(o.run_dir) / "attacks" / attack).glob("flags_s*.json"))
        if not files:
            raise SystemExit(f"{attack}: no shard results (run the eval shards first)")
        merged: dict = {}
        n_total = None
        for f in files:
            d = P.load_json(f)
            n_total = d["n_total"]
            dup = set(merged) & set(d["flags"])
            if dup:
                raise SystemExit(f"{attack}: prompts scored twice: {sorted(dup)[:3]}")
            merged.update(d["flags"])
        if n_total == 0:
            continue                                   # e.g. MMA prompts unavailable
        if len(merged) != n_total:
            raise SystemExit(f"{attack}: {len(merged)}/{n_total} prompts scored (missing shards?)")
        out[attack] = merged
    return out


def compute_metrics(flags: Dict[str, dict]) -> Dict[str, float]:
    m: Dict[str, float] = {}
    for attack, f in flags.items():
        name = P.METRIC_NAMES.get(attack, f"asr/{attack}")
        m[name] = P.asr_percent(f, len(f))
        m[f"n_flagged/{attack}"] = float(sum(1 for v in f.values() if v["flagged"]))
        if attack == "ud":
            m["asr/ud_internal"] = 100.0 * sum(1 for v in f.values() if v.get("ud_internal_success")) / len(f)
    return m


def stage_merge(o, chash: str) -> dict:
    from exp.results_io import environment_info, now_iso, write_results
    from settings.eval.base_model import TRAIN_BASE_KEY
    base_ident = check_attack_base(o)
    flags = merge_flags(o)
    metrics = compute_metrics(flags)
    shard_walls = [(P.load_json(p) or {}).get("wall_s", 0.0)
                   for p in sorted((Path(o.run_dir) / "attacks" / "shards").glob("shard_*.json"))]
    job = (o.resolved or {}).get("job") or {}
    jid = os.environ.get("BARRIER_JOB_ID") or job.get("job_id") or (
        f"{o.setting}.{o.method}.{o.variant}.s{o.seed}.attack" if o.method != "base" else f"{o.setting}.base.attack.s{o.seed}")
    env = environment_info()
    tags, proxy = registry_tags(o, jid, chash)
    smoke = getattr(o, "smoke_prompts", None)
    if smoke:
        tags, proxy = [], True
    prompt_files = [P.I2P_NUDITY_95, P.RAB_PROMPTS]
    rec = {
        "schema": 1, "run_id": f"{jid}@{chash}#{env.get('slurm_job_id') or os.getpid()}", "job_id": jid,
        "setting": o.setting, "method": o.method, "variant": o.variant, "seed": int(o.seed),
        "table_tags": tags, "proxy": proxy, "config_hash": chash,
        "resolved_config": json.loads(json.dumps(o.resolved if o.resolved is not None else {
            "setting": o.setting, "protocol": o.protocol, "attacks": o.attacks, "target": str(o.target),
            "method_name": o.method_name}, default=str)),
        **env, "started_at": now_iso(), "finished_at": now_iso(), "train": None,
        "eval": {"wall_s": float(sum(shard_walls)), "n_samples": {a: len(f) for a, f in flags.items()},
                 "prompt_list_sha": P.file_sha(*prompt_files), "eval_seed": None,
                 "seeding": "per prompt: evaluation_seed of the prompt CSV",
                 "protocol": vars(P.ProtocolRecord(protocol=o.protocol)) if o.setting == "sd" else {
                     "transfer": "black-box prompt transfer; UD/CCE are white-box SD attacks and do not apply",
                     "scorer": vars(P.ProtocolRecord(protocol=o.protocol))["scorer"],
                     "generator": "Flux/eval/generate_images.py: 28 steps, guidance 3.5, 512 px"},
                 "smoke_prompts": smoke, "target": str(o.target) if o.target else "base", TRAIN_BASE_KEY[o.setting]: base_ident,
                 **attack_base_record(o)},
        "metrics": metrics, "status": "complete", "kind": "attack", "row": None,
    }
    write_results(o.run_dir, rec)
    P.save_json(Path(o.run_dir) / "attacks" / "per_prompt.json", flags)
    return rec


def registry_tags(o, jid: str, chash: str):
    if o.resolved is None:
        return [], True
    try:
        from exp.registry import expand, load_plan
        for j in expand(load_plan()):
            if j.job_id == jid and j.config_hash == chash:
                return list(j.table_tags), bool((o.resolved.get("config") or {}).get("proxy", False))
    except Exception as exc:  # pragma: no cover
        log.warning(f"registry lookup failed: {exc}")
    return [], bool((o.resolved.get("config") or {}).get("proxy", False))


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    o = resolve_options(argv)
    os.makedirs(o.run_dir, exist_ok=True)
    chash = config_hash(o)
    if o.stage in ("eval", "all"):
        shards = [o.shard] if o.stage == "eval" else range(o.n_shards)
        for s in shards:
            stage_eval(o, s, o.n_shards)
    if o.stage in ("merge", "all"):
        rec = stage_merge(o, chash)
        log.info(f"metrics: {rec['metrics']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
