# PLAN_CHECK (R0, 2026-12-22)

**Will run:** the brief as written: main R/B table (3 settings × 3 methods × 3 seeds), then secondary tables (neighbour, attacks, seeded DDPM ablation, angles, drift, overhead), then P rows, following the seed spiral. Core `InTAct/` stays pinned (sha256 `a7ec22d7…` / `d08ac285…`).

**Deviations from the brief, all forced by the paper's own protocol (details in DECISIONS.md):**
1. **DDPM FID = 45k (5000/class), not 500/class.** The tex App. L states it. This is the single biggest compute change (sampling 50k images × 1000 steps per run, measured earlier at ~12 h/run on an RTX 4090).
2. **SD COCO = 30K** (paper Table 1), not 10k. Flux stays at 10K.
3. **Flux BARRIER = blocks 15–18, λ 0.5, lr 1e-3, 1000 steps, fp32** (the paper and run config), not blocks 12/18, λ 5, lr 5e-6.
4. **SD BARRIER λ is unresolved:** 0.5 (tex), 10 (template) or 1 (name of the evaluated checkpoint). Provisionally 1; the GMUM logs and the R1 reproduction gate decide.
5. **Baselines (provisional, final within 48 h):** DDPM: RL, SalUn (in repo), SEMU (needs the group's code). SD: ESD-u + retain loss, SalUn-nsfw, and AdvUnlearn (UNet variant) as "strong". No gradient-based method with a retain term appears in Table 1 itself (GLoCE, SAeUron, MACE, UCE and RECE are closed-form or adapter-based); AdvUnlearn is in Table 3. Flux: ESD-style + retain, SalUn-nsfw port, EraseAnything full.

**Compute:** the core is likely ~1.7–2× the brief's 440 GPU-h after (1) and (2). This is an unprofiled estimate; it gets replaced after the R1 measurements. If it's confirmed, the brief's cut order applies unchanged.

**Blockers right now:** no cluster access from this Mac (Athena rejects key auth; Helios host key changed). Old results and assets sit on GMUM behind its VPN. Until these are fixed I'm doing the work that needs no cluster: repo restructure, plugin/preserver code, tests, `exp/` tooling, the method survey, and CPU-side smoke tests.
