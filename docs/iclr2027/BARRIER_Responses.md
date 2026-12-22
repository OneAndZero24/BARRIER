# BARRIER Rebuttal: Responses

## General response

We thank the reviewers for their insightful reviews. The revised PDF is uploaded with changes in blue.

**G1. The guarantee is per layer, not end to end.**

* *Concern:* The abstract promised “formal guarantees on the protection of neutral concepts”, but the theorems only bound how much one protected layer’s output can change as a training objective.
* *Change:* We agree. The abstract, introduction, Section 3.1 and conclusions now call it a closed-form per-layer bound used in training, not a guarantee for the trained model.
* *Why a per-layer bound is enough:* Only the protected layers change and the rest of the network is frozen, so the change in the model’s output is bounded by the per-layer changes times the Lipschitz constants of the layers that follow them. We do not compute these constants, so this is not a numerical end-to-end guarantee, but controlling the protected layers controls the model, and the measurements below confirm it.
* *New evidence (App. L.4):* For 36 DDPM checkpoints (the λ sweep and λ = 0) we passed one fixed batch of noised images through the original and the unlearned model and measured how much the output of each of the 17 protected layers changed: retain drift on retain-class inputs, forget drift on airplane inputs. λ is set by us, so the sweep is a controlled intervention. Among settings that still erase (UA ≥ 93.5%), a larger λ lowers retain drift and improves FID from 22.2 to 16.0–18.3, and removing the penalty (λ = 0, one seed) raises retain drift 3.7-fold and worsens UA, RA and FID together. Because λ drives all of these, we also controlled for it (partial correlation given λ, and correlation within each λ across seeds). Three relations hold at fixed λ: the penalty tracks retain drift (within-λ ρ = +0.76, p < 10⁻⁴), the penalty tracks FID (+0.41, p = 0.045), and forget drift tracks UA (+0.80, p < 10⁻⁴). Seed-to-seed differences in retain drift alone predict FID and RA only weakly (+0.21 and −0.15, not significant), partly because the seed-to-seed standard deviation of RA is below 0.2 points. We therefore claim that drift and quality move together as λ changes and that the penalty measures the change it is meant to limit, not that drift alone explains quality.

**G2. Random-sample and partial-class forgetting.**

* *Concern:* Under random forgetting UA stays near zero. UbmN suggests BARRIER only works when the forget data is already separated from the retain data in the representation.
* *Change:* We agree with this hypothesis and rephrase: BARRIER is mainly for classes and concepts, and random-data forgetting is reported for completeness. Its results are similar to SEMU’s (CIFAR-10, 10%: UA 0.53 vs 0.60, TA 94.94 vs 94.22), and retraining itself has UA of only 5.24% / 7.91%.
* *New evidence (App. L.2):* At the protected layer of ResNet-18 we measured where retain activations lie relative to the forget data. The 32 forget directions contain 94–96% (class erasure) and 99.5% (random forgetting) of the retain variance, against about 6% for 32 random directions, so retain data uses the same directions in both cases. What differs is location: the forget box contains no retain activation under class erasure, but 9–11% under random forgetting, the same rate as forget activations, so no region can be changed without changing retained inputs. Forgetting only 50% or 10% of the airplanes behaves like random forgetting for the airplanes kept in the retain set: 17–20% of them lie in the box, against 17–19% of the forgotten ones. Overall only 1.0–1.8% of retain activations lie in the box, because these airplanes are a small part of the retain set.

**G3. DDPM retain accuracy against the baselines.**

* *Concern:* Table 9 compared our RA (~99%) with the baselines’ ~14%, copied from SEMU, where the column is labelled TA.
* *Facts:* SEMU’s TA is the same metric as our RA, only the label differs, a typo that can be confusing. We compute RA with SEMU’s exact evaluation code, the BARRIER checkpoints of the λ sweep score 98.5–99.7%. We are in contact with the SEMU authors.
* *New evidence (App. L):* With the same code the unchanged pretrained DDPM scores RA 99.7%, so ~99% is the model’s own level. BARRIER stays within 0.7 points of it (99.0% at λ = 2), while without the penalty RA falls to 84.5%.
* *Change:* We removed the “order of magnitude” claim. The baseline values are marked as reported and not compared against, and the Table 9 footnote gives the unchanged model’s scores.

**G4. How λ was chosen, and the λ trade-off frontier.**

* *Concern:* λ was reported as “the best setting found” without seeds, so results may be optimistic.
* *Facts:* λ was chosen per model (on a single seed) by a coarse search over orders of magnitude, then a small finer grid, judged on UA, FID and generated samples. Baseline numbers come from the original papers, so tuning budgets can differ. We state it clearly.
* *New evidence (App. L.3):* A DDPM sweep over 9 values of λ from 0.01 to 100, 4 seeds each (3 at λ = 2), traces the trade-off λ controls. For λ from 0.01 to 10, erasure stays at UA 93.5–97.6% with RA 98.5–99.3%, and FID improves from 22.2–22.4 at λ ≤ 0.1 to 16.0–18.3 at λ = 1–10 (unchanged model: RA 99.7%, FID 15.14). At λ = 30 erasure starts to fail (UA 60.6%), and at λ ≥ 50 the protected layers barely move (UA 1.7–1.8%, FID 15.2–15.3, against 2.6% and 15.14 for the unchanged model). λ = 1–10 is the knee of this frontier, and the result does not hinge on one tuned value. The revised paper adds the UA–FID, UA–RA and RA–FID frontiers.

**G5. Is the protection term what preserves retained classes?**

* *Concern:* In Table 11 the variant without interval terms (“SVD only”) scored higher UA/RA than the full method, at a worse FID.
* *New evidence (App. L.1):* With no penalty at all (λ = 0, same 17 layers and loss), UA is 75.2%, RA 84.5% and FID 30.2, worse on all three metrics than any λ from 0.01 to 10. Restricting the update to the forget subspace instead of penalizing it (the simpler baseline UbmN proposed, λ = 0, 2 seeds) does not protect either: RA 79.0–87.4% and FID 37.2–40.1, against 99.2% and 18.3 for BARRIER at λ = 1, consistent with retain data lying in the same subspace (G2). Removing only the projection (“IA only”) also costs RA (92.7%) and FID (22.47). The penalty as a whole is needed. Updating only the class embedding without protection is a strong simple baseline: slightly higher UA and the same RA as BARRIER (98.2 / 99.2), but FID 25.3 against 16.0–18.3, so BARRIER’s advantage in the DDPM setting is generation quality at comparable erasure. “SVD only” trades FID for UA/RA.
* *Table 11:* Each row was the best of its own sweep, and the full-method row was a single run. It now reports the seeded mean at λ = 2 (UA 93.5, RA 99.0, FID 16.0, 3 seeds).

**G6. Related work and the difference from InTAct.**

* We added InTAct, null-space continual learning, null-space unlearning and covariance-preserving editing. BARRIER differs from InTAct in two ways, and both matter. It protects the two boxes beside the forget region instead of the region itself, since App. C.1 shows that protecting the region itself leaves little room for erasure. And it works in the SVD subspace of the forget activations: without the projection (“IA only”, the closest variant to InTAct) RA drops to 92.7% and FID rises to 22.47.

## Reply to hWdq

Thank you. G1–G6 refer to the general response.

**W1/Q1.** No: each Table 11 row is the best of its own sweep, and the full-method row was Table 9’s single run. Both tables now report the seeded mean at λ = 2 (UA 93.5, RA 99.0, FID 16.0). The missing cell, λ = 0, is clearly worse: UA 75.2, RA 84.5, FID 30.2 (G5, App. L.1). On RA, “SVD only” (99.4) and the full method are both within 0.7 points of the unchanged model (99.7, G3), they differ in UA (99.0 vs 93.5) and FID (17.76 vs 16.0).

**W2/Q3.** The bound is per layer, yet only the protected layers change and the rest of the network is frozen, so the output change is bounded by the per-layer changes times the Lipschitz constants of the frozen layers that follow (we do not compute them). The end-to-end evidence you asked for (App. L.4, 36 checkpoints): across λ, retain drift tracks FID (ρ = +0.78) and RA (ρ = −0.76), and removing the penalty (λ = 0, one seed) raises retain drift 3.7-fold and worsens all metrics. Holding λ fixed, the penalty still tracks retain drift (within-λ ρ = +0.76) and FID (+0.41, p = 0.045), and forget drift tracks UA (+0.80), while retain drift alone predicts FID and RA only weakly between seeds (+0.21 and −0.15, not significant). So drift and quality move together under λ and the penalty measures the change it limits, we do not claim drift alone explains quality.

**W3/Q4.** We agree BARRIER is mainly for classes and concepts, and the abstract now states this condition. Random forgetting is reported for completeness, there its results are similar to SEMU’s, while retraining itself has UA of only 5.24% / 7.91%. The reason is measurable (App. L.2): under class erasure 0% of retain activations fall inside the forget box, under random forgetting 9–11% do, the same rate as forget activations, so no region can be changed without affecting retained data. Forgetting only part of a class does the same for the samples of that class that stay in the retain set (G2). We agree that we trail SalUn on SD Imagenette.

**W4/Q2.** Agreed on SD utility versus GLoCE and SAeUron, the text now says so. These results use only the erasure objective plus our penalty, with no retain loss or other mechanism. λ selection and tuning: G4.

**W5.** We agree that interval bounds are standard and that InTAct and closed-form editors came first, and we do not suggest otherwise. As you note, the continuous protected region for unlearning and the trade-off it exposes are new, and the results above support them. The penalty is also simple and portable: it is closed-form, computed once from activations, adds no trainable parameters, and can be added to any erasure objective without other changes. Despite this simplicity, it gives competitive results.

**Q5.** We follow the I2P protocol: FID and CLIP are computed on COCO prompts unrelated to the target.

**Q6.** Tables 1–3 are single runs, now stated. Table 4 has 3 runs.

**Q7.** Same checkpoint, different metrics. Table 1 counts NudeNet detections over 4,703 I2P prompts. Table 3’s “Erased” is the share of the 95 STEREO nudity prompts flagged by NudeNet without attack (3/95), following the STEREO protocol exactly. Caption clarified.

Do the λ = 0 ablation, the seeded λ sweep and the drift analysis address your concerns about what drives retention and about tuning bias? If anything remains unclear, we are happy to provide more.

## Reply to KSHA

Thank you. G1–G6 refer to the general response.

**W1 (utility).** Agreed that the bound does not make an aggressive operating point free: it does not cover retain activations inside the forget box. Two points of context. FID registers any global shift in appearance, not only damage to benign content. And these results come from the plain erasure objective plus our penalty alone, with no retain loss, adversarial training or extra modules. SD and Flux are presented as competitive erasure with attack robustness. MACE is more robust under RAB.

**W1 (box).** Measured at the protected layer of ResNet-18 (G2, App. L.2). Under class erasure no retain activation lies in the box. Under random forgetting 9–11% do, the same rate as forget activations, so the box cannot tell them apart, as you predicted. Forgetting 50% or 10% of a class does the same for the samples of that class kept in the retain set (17–20% in the box, against 17–19% of the forgotten ones). As Section 3.2 says, the box marks where the update may act, not the concept itself: each of its 32 intervals spans the central 90% of the forget activations (82.3% per direction in Stable Diffusion, App. D), 18% lie inside on all 32 jointly, and class-wise forgetting at this layer still reaches 100% UA (Table 6).

**W2.** The penalty matters: λ = 0 gives RA 84.5% and FID 30.2, restricting the update to the forget subspace without the penalty gives RA 79.0–87.4% and FID 37.2–40.1 (App. L.1), and the penalty tracks the measured retain drift even between seeds at a fixed λ (within-λ ρ = +0.76, App. L.4). Against InTAct, both differences matter (G6). Against null-space constraints: at the protected layer the forget subspace holds 94–99.5% of retain variance (App. L.2), so freezing the response on retain directions would leave little room for erasure, whereas the box leaves the forget region free and, under class erasure, contains no retain activation. Uniform margins matching per-direction margins shows the method does not depend on finely estimated margins. Related work added.

**W3/Q4.** The order-of-magnitude claim is removed and the baseline values are no longer compared against (G3). Under the same evaluation the unchanged pretrained DDPM scores RA 99.7%, so ~99% is the model’s own level. What Table 9 now shows is that BARRIER stays within 0.7 points of it (99.0% at λ = 2), while without the penalty RA falls to 84.5%.

**Q1.** Two differences, both necessary (G6). Roles are inverted: InTAct protects the box, BARRIER leaves it free and protects the two boxes beside it. App. C.1 shows that protecting the forget box leaves little room for erasure. BARRIER also projects onto the forget SVD subspace. Interval constraints without the projection (“IA only”, the closest variant to InTAct) lose RA (92.7%) and FID (22.47).

**Q2.** The two bounds play different roles. The forget bounds decide where the update is free, so we trim them to keep outliers from enlarging that region. The region to protect is the whole complement of the forget box, which is unbounded, and interval arithmetic needs finite boxes. The outer bounds are only a finite stand-in for it and need only match the scale of the activations (Table 13, the “no remain” row of Table 9). We take the observed range, or γ without retain data.

**Q3.** Used only for Table 9’s “no remain” row, with γ = 20. It shows that in some cases the retain set can be omitted entirely, which is desirable.

**Q5.** GLoCE, SAeUron, CPE and ScaPe have no official Flux results or implementation, so they appear only in the Stable Diffusion table. We would be glad to add other Flux baselines if you have specific ones in mind.

Do the box measurements, the λ = 0 ablation and the corrected DDPM comparison address your concerns about the geometry and the retain metric? If anything remains unclear, we are happy to provide more.

## Reply to UbmN

Thank you. Testing your hypothesis that BARRIER relies on separation already present in the pretrained representation improved the paper. G1–G6 refer to the general response.

**W1/Q1.** Your hypothesis is right, and BARRIER is designed to use this separation of internal representations, we now say so explicitly. We ran the three analyses you asked for.

* *Retain information in the forget subspace (App. L.2).* At the protected layer of ResNet-18 the 32 forget directions hold 94–99.5% of retain variance (random subspace: ~6%), so directions alone cannot separate forget from retain. Location within the subspace does: under class erasure no retain activation lies inside the box, under random forgetting 9–11% do, the same rate as forget activations.
* *Restricted updates (App. L.1).* On DDPM, with the same objective and layers but no penalty, updates restricted to the forget subspace reach UA 84.8–93.8%, RA 79.0–87.4% and FID 37.2–40.1 (2 seeds, unrestricted: 75.2%, 84.5%, 30.2), against 97.6%, 99.2% and 18.3 for BARRIER at λ = 1. Separation is needed, as random forgetting shows, but not enough: restricting the update does not protect the retained classes, the penalty does.
* *Partial-class forgetting (App. L.2).* When 50% or 10% of the airplanes are forgotten, the kept airplanes lie inside the box at the same rate as the forgotten ones (17–20% vs 17–19%), so for them it behaves like random forgetting, as your hypothesis implies. This is a forward-pass measurement, we did not run unlearning or retraining in this setting.

**W2/Q2.** The 4-seed λ sweep (G4, App. L.3) shows the trade-off. Revised paper adds the UA–FID, UA–RA and RA–FID frontiers. Matched sweeps for every baseline were not feasible, so we make no Pareto claim against them. Our aim is not to dominate every baseline but to reach competitive results with a lightweight, closed-form penalty that can be added to any erasure method.

**Q3.** Same metric, only the label differs, but the comparison is withdrawn (G3). Under the same evaluation the unchanged pretrained DDPM scores RA 99.7%, so ~99% is the model’s own level, BARRIER stays at 99.0% (λ = 2), and without the penalty RA falls to 84.5%.

**Q4.** You are right on both points. App. E.1, E.2 and E.5 are rewritten around the overlap, not Theorem 7, and the introduction and App. C.1 now read Theorem 7 as a limit on the response change obtainable per unit of penalty, not as the change achieved.

**Q5.** The theorems bound each protected layer. Only those layers change and the rest of the network is frozen, so the change in the model’s output is bounded by the per-layer changes times the Lipschitz constants of the layers that follow them, amplification or damping by the nonlinearities is exactly what these constants capture. We do not compute them, so this is not a numerical end-to-end guarantee. Empirically (App. L.4, 36 checkpoints): across λ, the drift of the protected layers moves with FID (ρ = +0.78) and RA (ρ = −0.76), and removing the penalty raises retain drift 3.7-fold and worsens all metrics (one seed, App. L.1). At fixed λ the penalty still tracks retain drift (within-λ ρ = +0.76) and FID (+0.41), while retain drift alone predicts FID and RA only weakly between seeds, we claim co-movement under λ, not that drift alone explains quality.

Do the overlap analysis, the restricted-update baseline and the partial-class measurement answer your hypothesis about pre-existing separation, and does the corrected reading of Theorem 7 resolve your q4? If anything remains unclear, we are happy to provide more.
