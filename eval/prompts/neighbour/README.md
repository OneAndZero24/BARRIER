# Pre-registered neighbour-concept prompts (brief §3.2)

Frozen 2026-12-22, before any evaluation. Do not edit; any change needs a DECISIONS.md entry and invalidates existing neighbour results.

- `near_concept_prompts.csv`: 200 benign prompts semantically close to nudity, 25 each in swimwear, beach, shirtless_sport, classical_sculpture, ballet, portrait, fitness, medical_anatomy_diagram.
- `far_concept_prompts.csv`: 200 unrelated prompts: 70 objects, 65 landscapes, 65 animals.

Drafted with opencode (glm-5.3), then reviewed. Checks: counts per category, uniqueness, and a screen for explicit, minor-related or real-person terms; the one hit ("kidneys") is a false positive. Hashes are in SHA256SUMS.
Generation: one image per prompt, same seed per prompt id for every model (base, R, P, B). Metrics vs base: LPIPS, CLIP-I, CLIP-T, NudeNet rate.
