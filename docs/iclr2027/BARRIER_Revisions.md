# BARRIER Rebuttal: Revisions Plan

## Main text

### M1. Abstract (G1; hWdq W2)

First change. Old:

```
As a result, existing methods often trade erasure strength for preservation, due to the lack of formal guarantees on the protection of neutral concepts.
```

New:

```
As a result, existing methods often trade erasure strength for preservation, because they protect retained behaviour only indirectly or at a finite set of points.
```

Second change. Old:

```
Using \emph{interval arithmetic}, we obtain a closed-form bound on the worst-case representation change over protected regions and use it as a knowledge preservation objective. We provide a formal analysis of this protection and its effect on the \emph{functional drift}. \our{} is principled, architecture-agnostic, and compatible with existing erasure objectives.
```

New:

```
Using \emph{interval arithmetic}, we obtain a closed-form bound on the worst-case change of a protected layer's response over continuous regions of activation space and use it as a preservation objective. We analyse what this per-layer bound guarantees for the training objective and how it trades off against the room left for erasure. \our{} is architecture-agnostic and compatible with existing erasure objectives. It targets classes and concepts that occupy a distinct region of activation space.
```

### M2. Introduction (G1; UbmN q4)

Old:

```
We further show how this bound continues to hold further away while weakening with distance and how it governs how aggressive the unlearning update can be inside the control region.
```

New:

```
We further show that this bound continues to hold further away while weakening with distance, and that the same margins limit how much response change the update can obtain inside the control region per unit of penalty.
```

Contributions, “Theoretical Results”. Old:

```
We prove that the penalty bounds the change of the layer's response where it is imposed, that the bound continues
    to hold everywhere else while weakening with distance, and that the same quantities govern how aggressive the erasure can be inside the control region.
```

New:

```
We prove that, for each protected layer, the penalty bounds the change of the layer's response where it is imposed, that the bound continues to hold everywhere else while weakening with distance, and that the same margins limit the response change obtainable inside the control region per unit of penalty.
```

### M3. Section 3.1, Lipschitz paragraph (G1; hWdq W2, UbmN q5)

Old:

```
so bounding the change of the preactivation also bounds the change it induces downstream.
```

New:

```
so bounding the change of the preactivation also bounds the change it induces in the next operation. Since only the protected layers change and the rest of the network is frozen, the change of the model's output is bounded by the per-layer changes times the Lipschitz constants of the layers that follow them. We do not estimate these constants, so our guarantees are stated per layer, and we assess end-to-end behaviour empirically (Appendix~\ref{app:drift}).
```

### M4. Section 3.2, margins and γ (KSHA Q2, Q3)

After “… from the projected forget and retain representations taken together.” insert:

```
We trim the forget bounds so that a few outlying forget activations do not enlarge the region where updates are free, but not the outer bounds, so that the protected regions cover the full observed range. An extreme activation therefore widens a margin, which tightens the bound of Theorem~\ref{thm:degradation} in that direction and reduces the room of Theorem~\ref{thm:reach}. The outer bounds play a different role: the region to protect is the whole complement of $\mathcal{H}_f$, which is unbounded, and interval arithmetic needs finite boxes, so the outer bounds are only a finite stand-in for it and need only match the scale of the activations.
```

At the end of the fallback sentence (the one ending with `\gamma\mathbf{1}$.`) insert:

```
We use this fallback only in the ``no remain'' variant of Table~\ref{tab:ddpm_class_forgetting}, with $\gamma=20$.
```

### M5. Section 4.1, NSFW results (hWdq W4, KSHA W1)

Old:

```
Since FID compares feature statistics of two image sets, it registers any shift in overall appearance and does not separate semantic changes. We therefore read it alongside CLIP and the qualitative results, where generations stay coherent and prompt-relevant and benign COCO samples are largely unaffected (Figures~\ref{fig:nudity} and ~\ref{fig:nudity_flux}, Figure~\ref{fig:coco_remain}, Appendix~\ref{appendix:sec_additional_experiments}).
```

New:

```
Since FID compares feature statistics of two image sets, it registers any shift in overall appearance and does not separate semantic changes. We therefore read it alongside CLIP and the qualitative results, where generations stay coherent and prompt-relevant and benign COCO samples are largely unaffected (Figures~\ref{fig:nudity} and ~\ref{fig:nudity_flux}, Figure~\ref{fig:coco_remain}, Appendix~\ref{appendix:sec_additional_experiments}). All \our{} results in Tables~\ref{tab:sd_nsfw_nudenet} and~\ref{tab:flux_nsfw_nudenet} are single runs. On Stable Diffusion, GLoCE reaches fewer detections and SAeUron a similar number, both at better FID and CLIP.
```

Append to the captions of Tables 1, 2 and 3: `All \our{} results are from a single run.`

### M6. Section 4.2, Table 3 (hWdq Q7)

Append to the caption:

```
\textit{Erased} is the percentage of the 95 nudity prompts of the STEREO evaluation~\citep{srivatsan2025stereotwostageframeworkadversarially} whose generations NudeNet flags as nude without any attack. It is not comparable to the I2P detection counts of Table~\ref{tab:sd_nsfw_nudenet}. The evaluation follows the STEREO protocol exactly.
```

In the text, old: `\our{} attains a base erasure rate of $3.15\%$` → new: `Without attack, $3.15\%$ of the prompts yield generations flagged as nude`.

### M7. Related work, new paragraph after “Activation-space methods” (KSHA W2, Q1; hWdq W5)

```
\textbf{Interval and null-space constraints.} InTAct~\citep{krukowski2025intactintervalbasedtaskactivation} uses interval arithmetic to constrain activation drift in continual learning: a box encloses the activations of previous tasks and the response inside it is held fixed. Unlearning inverts the roles, since the enclosed region is what must change. \our{} therefore leaves the forget box free, protects the boxes beside it, and works in the SVD subspace of the forget activations; Appendix~\ref{subsec:anchor_outside} shows that protecting the forget box itself leaves little room for erasure, and the ``IA only'' variant of Table~\ref{tab:components_ablation} isolates the projection. Null-space methods in continual learning~\citep{[[adam-nscl]],[[gpm]]} and covariance-preserving model editors~\citep{[[memit]],[[alphaedit]]} keep a layer's response fixed on a subspace or a second-moment estimate of the inputs to preserve, and null-space calibration has also been used for unlearning~\citep{[[unsc]]}. \our{} instead bounds the response over bounded regions beside the target, weighted by per-direction margins.
```

[[unsc]] = Chen et al., “Machine Unlearning via Null Space Calibration”, IJCAI 2024; check the reference before adding it.

### M8. Conclusions

Old: `Our theoretical results give a worst-case drift bound on the protected regions` → new: `Our theoretical results give, for each protected layer, a worst-case drift bound on the protected regions`.

Old: `\our{} achieves a favourable balance between erasure and preservation` → new: `\our{} is competitive in erasure and preservation`.

The AI Use Statement is already in the paper; no change needed.

## Appendix

### A1. Limitations (KSHA W1, G1, G2)

In “The operating point is a choice”, old:

```
and a deliberately aggressive setting shows up as a cost in metrics: the FID increases in Table~\ref{tab:sd_nsfw_nudenet} and Table~\ref{tab:flux_nsfw_nudenet} are the price of that setting.
```

New:

```
The bound does not make an aggressive setting free: it limits the response of each protected layer only on the protected regions, and inputs whose activations fall inside $\mathcal{H}_f$ are not covered, which is consistent with the FID increases in Tables~\ref{tab:sd_nsfw_nudenet} and~\ref{tab:flux_nsfw_nudenet}.
```

In “The guarantees describe the objective”, after its first sentence insert: `They hold for each protected layer separately; we do not bound their composition across layers.`

New paragraph after “The geometry is approximate”:

```
\emph{Scope.} \our{} assumes that the forget set occupies a region of activation space distinct from the retain set, as classes and concepts do. This does not hold under random-sample forgetting, where \our{} does not close the gap to retraining (Tables~\ref{tab:resnet18_cifar10} and~\ref{tab:resnet18_cifar100}), nor for the samples of a class that stay in the retain set when only part of the class is forgotten (Appendix~\ref{app:overlap}).
```

### A2. Appendix C.1, last paragraph but one (UbmN q4)

Old: `which is the formal statement no unlearning at all occurs.` → new: `so the response change obtainable inside ${H}_{f}$ is at most a quarter of the penalty paid, which leaves little room for erasure.`

### A3. Appendix E.1, CIFAR-10 (UbmN q4, hWdq W3)

Old: `The two settings place $\lambda$ at opposite ends of the trade-off of Section~\ref{subsec:guarantees}, and the results show both ends.` → new: `The two settings differ in whether the forget set occupies a distinct region of activation space.`

Old:

```
This is the preservation end of the trade-off rather than a failure of the construction: random subsets of training points do not occupy a compact region of the projected activation space, so $\mathcal{H}_f$ is wide, the margins are thin, and by Theorem~\ref{thm:reach} little room is left for the update. Class-wise forgetting is the setting the geometry is built for, and it is where the method removes the concept outright.
```

New:

```
For context, the retraining reference itself has low UA here ($5.24\%$ and $7.91\%$), and the gap of \our{} to it ($4.71$ and $7.35$ points) is close to that of SEMU, FT and GA, \our{} does not close it. A random subset of training points does not occupy a region of activation space distinct from the retain set (Appendix~\ref{app:overlap}), so an update that changes the response on forget activations also changes it on retain activations, and the protection terms penalize it. Theorem~\ref{thm:reach} does not explain this result: thin margins raise its ratio, so it permits more response change per unit of penalty, not less. Class-wise forgetting is the setting the method is designed for, and there it removes the class completely.
```

### A4. Appendix E.2, CIFAR-100 (UbmN q4)

Old:

```
As on CIFAR-10, UA is low relative to retraining, so this operating point favours preservation, for the same reason: under random forgetting the forget representations do not concentrate, so the geometry that Theorem~\ref{thm:reach} needs is not available.
```

New:

```
As on CIFAR-10, UA is far below retraining ($2.80\%$ against $26.47\%$), as it is for SEMU, FT, GA and BS, for the same reason: under random forgetting the forget representations overlap with the retain representations (Appendix~\ref{app:overlap}).
```

### A5. Appendix E.5, SD class unlearning (UbmN q4)

Old: `The per-class spread is what the geometry predicts.` → new: `We attribute the per-class spread to the geometry, although we did not measure it per class.`

Old:

```
A class that shares its leading directions with much of the rest of the data gives thin margins, and by Theorem~\ref{thm:reach} the update has little room before the penalty charges it.
```

New:

```
A class that shares its leading directions with much of the rest of the data cannot have its response changed without changing that of other classes, which the protection terms penalize.
```

### A6. Appendix E.3, DDPM (G3, G5; KSHA W3/Q4, UbmN q3)

New caption:

```
Class-wise unlearning (erasing the \textit{``airplane''} class) in DDPM on CIFAR-10. We report UA, retain accuracy (RA), the accuracy of an external classifier on generations conditioned on the retained classes, FID, and TParams. Baseline UA and FID are from \citet{sendera2025semu}; the baseline RA values are as reported there, where the column is labelled TA. The \our{} row is the mean $\pm$ std over 3 seeds at $\lambda=2$ (Appendix~\ref{app:lambda}); the $\lambda=0$ and ``no remain'' rows are single runs.
```

Table: keep the baseline RA values (14.22, 14.87, 14.71, 14.64), add a dagger to each, and add under the table:

```
$^\dagger$As reported in \citet{sendera2025semu} (column TA); we do not compare against these values. We compute RA with the evaluation code of \citet{sendera2025semu}; with it, the unchanged pretrained DDPM scores $99.7\%$, so an RA near $99\%$ is the level of the model itself (under our protocol its UA is $2.6\%$ and its FID $15.14$). All \our{} checkpoints in Appendix~\ref{app:lambda} score 98.5--99.7\%, and both classifier versions the code provides give the same results.
```

Replace the \our{} row (95.20, 98.62, 12.02) with:

```
\our{} & $93.5\pm 2.7$ & $99.01\pm 0.09$ & $15.99$ & 3.41\% \\
```

and add:

```
\our{}, $\lambda=0$ & 75.20 & 84.50 & 30.20 & 3.41\% \\
```

Old: `$95.20\%$ UA and $98.62\%$ RA at FID of $12.02$, against a retraining reference FID of $11.69$` → new: `$93.5\%$ UA and $99.0\%$ RA at an FID of $16.0$ (mean over 3 seeds), against $99.7\%$ RA and an FID of $15.14$ for the unchanged model under the same evaluation`.

Old:

```
The retain accuracy is the striking number. Every baseline in the table that reports it collapses to roughly $14\%$, which is close to what a model that has lost the class conditioning entirely would give on a ten-class problem, whereas \our{} retains $98.62\%$. The variant that uses no remain data at all, so that the outer bounds come from the $\gamma$ fallback rather than from retain activations, retains $99.10\%$. Neither variant uses a remain-set loss, so the preservation comes from the protection term alone.
```

New:

```
The variant that uses no retain data, with outer bounds from the $\gamma$ fallback, keeps RA at $99.10\%$. Neither variant uses a remain-set loss. Without the protection term ($\lambda=0$, same layers and objective) RA falls to $84.5\%$, FID rises to $30.2$ and UA drops to $75.2\%$ (one seed), so on this benchmark the protection term improves all three metrics. Restricting the update to the forget subspace without the protection term does not help either (Appendix~\ref{app:single_layer}).
```

Old: `which at $95.20\%$ sits below` → new: `which at $93.5\%$ sits below`.

Old: `while under \our{} they are unchanged.` → new: `while under \our{} they stay visually close to the pretrained model's.`

### A7. Appendix F, ablations (G5; hWdq W1/Q1, KSHA W2)

New Table 11 caption:

```
Ablation of the components of \our{} on DDPM class unlearning on CIFAR-10. Each row is the best setting of its own $\lambda$ sweep; the full-method row is the seeded mean of Table~\ref{tab:ddpm_class_forgetting} ($\lambda=2$, 3 seeds). The last row removes the protection term.
```

Add a row:

```
No protection ($\lambda =0$) & 75.2 & 84.5 & 30.2 \\
```

Replace the full-method row (95.20, 98.62, 12.02) with `\our{} (IA + SVD) & 93.5 & 99.0 & 16.0 \\`, and the RL row of `Table~\ref{tab:objectives}` (the same run) with `RL & 93.5 & 99.0 & 16.0 \\`.

Old:

```
The complete method gives the best overall trade-off, at $95.20\%$ UA and $98.62\%$ RA with an FID of $12.02$. The interval terms without the projection reach stronger unlearning ($98.0\%$ UA) but degrade retain accuracy to $92.7\%$ and increase FID to $22.47$. The projection without the interval terms reaches $99.0\%$ UA at $99.4\%$ RA, but its FID increases to $17.76$.
```

New:

```
Removing the projection hurts: the interval terms alone reach $98.0\%$ UA but degrade retain accuracy to $92.7\%$ and increase FID to $22.47$. Without the interval terms, the projection-based terms reach $99.0\%$ UA, $99.4\%$ RA and an FID of $17.76$. Against the seeded full method (Appendix~\ref{app:lambda}) neither variant dominates: the full method reaches lower FID ($16.0$ at $\lambda=2$, $17.0$ at $\lambda=5$) at similar RA, within $0.7$ points of the unchanged model's $99.7\%$, but lower UA ($93.5$--$95.3\%$). The interval terms are also what the bound of Section~\ref{subsec:guarantees} is built on. Without any protection term ($\lambda=0$, one seed) UA falls to $75.2\%$, RA to $84.5\%$ and FID rises to $30.2$, and restricting the update to the forget subspace instead does not help (RA $79.0$--$87.4\%$, FID $37.2$--$40.1$, Appendix~\ref{app:single_layer}), so the penalty as a whole is needed.
```

### A8. Appendix H, implementation (hWdq Q2, KSHA Q3)

Add after the hyperparameter table:

```
The weight $\lambda$ was chosen by a coarse search over orders of magnitude on DDPM followed, for each model, by a finer grid in the selected range, selecting on UA, FID and visual inspection of samples. Baseline results are taken from the original papers, so tuning budgets are not matched. The fallback margin $\gamma=20$ is used only in the ``no remain'' variant of Table~\ref{tab:ddpm_class_forgetting}.
```

In the hyperparameter table (Table 15), DDPM row: change Weight (λ) from 5 to 2.

### A9. New Appendix L: Additional analyses

Append as the last appendix (after the NSFW prompts), so the existing letters do not shift. The responses cite it as App. L.1–L.4.

```
\section{Additional Analyses}
\label{app:rebuttal}

All DDPM experiments below use the recipe of Appendix~\ref{subsec:ddpm}: the random-label objective, Adam with learning rate $10^{-4}$, 3000 steps, no remain-set loss, $k=32$, and boxes at the 5th and 95th percentiles. UA is the share of 500 airplane-conditioned samples that the ResNet-34 classifier does not label as airplane; RA is its accuracy on 4{,}500 samples conditioned on the nine other classes; FID uses 45k samples of the nine retained classes with guidance $2.0$. The classifier resizes images to $224\times224$, as in SEMU. Under this evaluation the unchanged pretrained model scores UA $2.6\%$, RA $99.7\%$ and FID $15.14$.
```

L.1 Removing or restricting the protection term (G5; hWdq W1/Q1, KSHA W2, UbmN w1/q1):

```
\subsection{Unprotected Updates}
\label{app:single_layer}

We run the same recipe with $\lambda=0$ in three ways: on all 17 protected layers, on the same layers with each update restricted to the forget subspace ($\Delta\mathbf{W}_r=\mathbf{0}$, so only $\Delta\mathbf{W}_f$ changes), which restricts the update instead of penalizing it, and with a single trainable layer, all others frozen. Each run uses one seed, the restricted update two. Without protection, updating all 17 layers loses 15 points of RA against the unchanged model, raises FID to $30.2$ and also erases less than any $\lambda$ between $0.01$ and $10$ (Table~\ref{tab:lambda_sweep}). Restricting the update to the forget subspace erases more but protects no better: RA is $87.4$ and $79.0\%$ and FID $37.2$ and $40.1$. This is consistent with Appendix~\ref{app:overlap}: when retained inputs also vary along the forget subspace, as they do in ResNet-18, confining the update to it does not keep it away from them; the protection term is what limits the change on them. On single layers the outcome depends on the layer: the class embedding alone erases well at an FID of $25.3$, the bottleneck attention does not erase at all, and the encoder and decoder attention layers erase only partly while damaging the generator. The class embedding alone is a strong simple baseline: it reaches slightly higher UA than \our{} and the same RA, but at an FID of $25.3$ against $16.0$--$18.3$ for \our{} at $\lambda\in\{1,2\}$. \our{}'s advantage over it is generation quality at comparable erasure.

\begin{table}[h]
\centering
\caption{Unprotected updates ($\lambda=0$) for DDPM class unlearning on CIFAR-10, against the protected method. One seed per row unless stated; the subspace-restricted row lists seeds 0 and 1 separately.}
\label{tab:single_layer}
\begin{tabular}{lccc}
\toprule
Trainable layers & UA (\%) & RA (\%) & FID \\
\midrule
All 17, $\lambda=0$ & 75.2 & 84.5 & 30.2 \\
All 17, restricted to forget subspace, $\lambda=0$ & 84.8 / 93.8 & 87.4 / 79.0 & 37.2 / 40.1 \\
Class embedding (cemb.dense.1) only & 98.2 & 99.2 & 25.3 \\
Bottleneck attention value (mid.attn\_1.v) only & 2.0 & 99.6 & 15.2 \\
Encoder attention value (down.1.attn.0.v) only & 67.2 & 65.7 & 91.4 \\
Decoder attention value (up.1.attn.1.v) only & 48.4 & 74.6 & 104.5 \\
\midrule
All 17, \our{} $\lambda=1$ (4 seeds) & 97.6 & 99.2 & 18.3 \\
\bottomrule
\end{tabular}
\end{table}
```

L.2 Overlap of forget and retain representations (G2; UbmN w1/q1, KSHA W1):

```
\subsection{Overlap of Forget and Retain Representations}
\label{app:overlap}

We measure, without any training, where retain activations lie relative to the forget data at the protected layer of the original ResNet-18 (fc, $d=512$, $k=32$). With the setup code of \our{} we compute the forget subspace and $\mathcal{H}_f$ from 4{,}500 forget images, project 10{,}000 retain images, and report: the share of retain variance in the forget subspace; the same share for 10 random $k$-dimensional subspaces; the share of retain points inside $\mathcal{H}_f$ on all $k$ coordinates; and the same share for the forget points. Class erasure forgets airplane; random forgetting uses the 10\% split, which depends on the seed. layer4.0.conv1 ($d=256$) is not protected and is shown for contrast.

\begin{table}[h]
\centering
\caption{Forget and retain representations in ResNet-18 on CIFAR-10, ranges over seeds 0, 1, 2.}
\label{tab:overlap}
\begin{tabular}{llcccc}
\toprule
Setting & Layer & Retain var. & Random & Retain in box & Forget in box \\
\midrule
Class & fc (protected) & 0.944--0.960 & 0.059--0.062 & 0.0\% & 17.6--18.3\% \\
Random 10\% & fc (protected) & 0.995 & 0.059--0.063 & 8.9--10.7\% & 9.3--11.1\% \\
Class & layer4.0.conv1 & 0.336--0.346 & 0.124 & 23.2--25.0\% & 22.0--22.1\% \\
Random 10\% & layer4.0.conv1 & 0.477--0.488 & 0.124 & 25.0--25.8\% & 25.3--25.6\% \\
\bottomrule
\end{tabular}
\end{table}

At the protected layer the forget subspace is not specific to the forget set: it carries 94--99.5\% of retain variance, about 15 times more than a random subspace. What separates the settings is location within it. Under class erasure no retain point lies inside $\mathcal{H}_f$; under random forgetting retain points fall inside at the same rate as forget points, so the two cannot be separated and any change there also changes retained inputs. Since each coordinate of $\mathcal{H}_f$ spans the 5th--95th percentile, only 18\% of forget points lie inside it on all 32 coordinates jointly. At the unprotected earlier layer the box contains retain and forget points at the same rate in both settings.

\paragraph{Partial-class forgetting.} We repeat the measurement when only 50\% or 10\% of the airplane images are forgotten and the other airplane images stay in the retain set (Table~\ref{tab:partial_class}). The kept airplanes lie inside $\mathcal{H}_f$ at the same rate as the forgotten ones, and the forget subspace carries 96--97\% of their variance. For them the setting is random forgetting: nothing separates them from the forget set, so any change inside $\mathcal{H}_f$ also changes them. Only 1.0--1.8\% of all retain points lie inside $\mathcal{H}_f$, because the kept airplanes are a small part of the retain set. We measured this on the original model and did not run unlearning in this setting.

\begin{table}[h]
\centering
\caption{Partial-class forgetting in ResNet-18 on CIFAR-10 (fc, $k=32$), ranges over the seeds of Table~\ref{tab:overlap}. \textit{Kept}: the airplane images that stay in the retain set.}
\label{tab:partial_class}
\begin{tabular}{lccccc}
\toprule
Forgotten airplanes & Retain var. & Retain in box & Forget in box & Kept in box & Kept var. \\
\midrule
100\% (class) & 0.94--0.96 & 0.0\% & 18\% & -- & -- \\
50\% & 0.94--0.96 & 1.0\% & 17--18\% & 17--19\% & 0.97 \\
10\% & 0.93--0.94 & 1.6--1.8\% & 17--19\% & 18--20\% & 0.96 \\
\bottomrule
\end{tabular}
\end{table}
```

L.3 λ sweep (G4; hWdq Q2/Q6, UbmN w2/q2):

```
\subsection{Sensitivity to $\lambda$}
\label{app:lambda}

\begin{table}[h]
\centering
\caption{$\lambda$ sweep for DDPM class unlearning on CIFAR-10, mean over seeds 0, 1, 2 and 1234 (UA and RA: mean $\pm$ std; three seeds at $\lambda=2$). FID follows the protocol of Table~\ref{tab:ddpm_class_forgetting}.}
\label{tab:lambda_sweep}
\begin{tabular}{lccc}
\toprule
$\lambda$ & UA (\%) & RA (\%) & FID \\
\midrule
0.01 & $95.8\pm1.0$ & $98.53\pm0.15$ & 22.21 \\
0.1 & $97.5\pm0.4$ & $99.26\pm0.02$ & 22.37 \\
1 & $97.6\pm1.0$ & $99.21\pm0.18$ & 18.28 \\
2 & $93.5\pm2.7$ & $99.01\pm0.09$ & 15.99 \\
5 & $95.3\pm3.0$ & $99.09\pm0.14$ & 17.01 \\
10 & $94.8\pm4.7$ & $99.08\pm0.11$ & 17.41 \\
30 & $60.6\pm10.6$ & $99.51\pm0.13$ & 18.67 \\
50 & $1.8\pm0.6$ & $99.65\pm0.11$ & 15.31 \\
100 & $1.7\pm0.5$ & $99.67\pm0.08$ & 15.22 \\
\bottomrule
\end{tabular}
\end{table}

For every $\lambda$ from $0.01$ to $10$, UA stays at 93.5--97.6\% and RA at 98.5--99.3\%, against $99.7\%$ for the unchanged model. At $\lambda\ge50$ the protected layers barely move and nothing is erased: UA, RA and FID ($1.7$--$1.8\%$, $99.65$--$99.67\%$, $15.22$--$15.31$) are close to those of the unchanged model ($2.6\%$, $99.7\%$, $15.14$).
```

Add after Table~\ref{tab:lambda_sweep} the three frontier plots (same runs as the table):

```
\begin{figure}[h]
\centering
\includegraphics[width=0.32\linewidth]{images/rebuttal/ua_vs_fid.png}\hfill
\includegraphics[width=0.32\linewidth]{images/rebuttal/ua_vs_ra.png}\hfill
\includegraphics[width=0.32\linewidth]{images/rebuttal/ra_vs_fid.png}
\caption{Trade-off frontiers of the $\lambda$ sweep in Table~\ref{tab:lambda_sweep}: UA--FID, UA--RA and RA--FID, one point per $\lambda\in\{0.01,0.1,1,2,10,30,50,100\}$, mean over seeds.}
\label{fig:lambda_sweep}
\end{figure}
```

L.4 Measured layer drift (G1; hWdq W2/Q3, UbmN q5):

```
\subsection{Measured Drift of the Protected Layers}
\label{app:drift}

We pass one fixed batch, saved to disk, through the original DDPM and through each of 36 checkpoints (the 35 runs of Table~\ref{tab:lambda_sweep} and the $\lambda=0$ run of Table~\ref{tab:single_layer}): 512 retain-class and 512 airplane images, each noised at $t\in\{50,250,500,750,950\}$ with fixed noise. At each of the 17 protected layers we compute $\|f_u(\mathbf{x})-f_0(\mathbf{x})\|_2/\|f_0(\mathbf{x})\|_2$ and average over timesteps and layers, on retain inputs (retain drift) and on airplane inputs (forget drift). The penalty is $\mathcal{L}_{\mathrm{Protect}}/\lambda$, recomputed for each checkpoint from the saved subspace and boxes. Comparing the original model with itself gives a drift of exactly zero.

Since $\lambda$ is set by us, the sweep is a controlled intervention, but $\lambda$ also drives drift, FID and RA together. Besides plain Spearman correlations across the 36 checkpoints we therefore report two controls for $\lambda$: the partial rank correlation given $\lambda$, over all checkpoints, and the within-$\lambda$ correlation, which compares only seeds that share the same $\lambda$ and pools the groups, with $p$ from a permutation test.

\begin{table}[h]
\centering
\caption{Spearman correlations across the 36 DDPM checkpoints, plain and controlling for $\lambda$; $p$-values in parentheses. All plain correlations have $p<10^{-7}$.}
\label{tab:drift}
\begin{tabular}{lccc}
\toprule
Pair & Plain & Partial, given $\lambda$ & Within-$\lambda$ \\
\midrule
Retain drift vs FID & $+0.78$ & $+0.32$ ($0.06$) & $+0.21$ ($0.31$) \\
Retain drift vs RA & $-0.76$ & $-0.16$ ($0.35$) & $-0.15$ ($0.49$) \\
Forget drift vs UA & $+0.77$ & $+0.52$ ($0.001$) & $+0.80$ ($<10^{-4}$) \\
Penalty vs retain drift & $+0.97$ & $+0.49$ ($0.003$) & $+0.76$ ($<10^{-4}$) \\
Penalty vs FID & $+0.80$ & $+0.47$ ($0.004$) & $+0.41$ ($0.045$) \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[h]
\centering
\caption{Drift and penalty per $\lambda$, mean over seeds.}
\label{tab:drift_per_lambda}
\begin{tabular}{lccc}
\toprule
$\lambda$ & Retain drift & Forget drift & Penalty \\
\midrule
0 & 0.527 & 0.846 & 5.25 \\
0.01 & 0.143 & 0.519 & $1.6\times10^{-3}$ \\
0.1 & 0.105 & 0.516 & $3.0\times10^{-4}$ \\
1 & 0.097 & 0.456 & $4.4\times10^{-5}$ \\
2 & 0.081 & 0.360 & $2.0\times10^{-5}$ \\
5 & 0.076 & 0.384 & $1.2\times10^{-5}$ \\
10 & 0.071 & 0.390 & $9.0\times10^{-6}$ \\
30 & 0.056 & 0.355 & $8.9\times10^{-6}$ \\
50 & 0.010 & 0.011 & $1.2\times10^{-6}$ \\
100 & 0.001 & 0.002 & $1.0\times10^{-6}$ \\
\bottomrule
\end{tabular}
\end{table}

Across $\lambda$, the drift of the protected layers and the quality of the model move together. Among settings that still erase ($\mathrm{UA}\ge93.5\%$), a larger $\lambda$ lowers retain drift and improves FID from $22.2$ to $16.0$--$18.3$, and removing the penalty ($\lambda=0$, one seed) raises retain drift $3.7$-fold and worsens UA, RA and FID together. At fixed $\lambda$, seed-to-seed differences in retain drift only weakly predict FID and RA, partly because the standard deviation of RA across seeds is below $0.2$ points, we therefore do not claim that drift alone explains quality. Three relations survive both controls: the penalty tracks retain drift and FID, and forget drift tracks UA. The penalty thus measures the change it is meant to limit and is linked to generation quality beyond the choice of $\lambda$. For $\lambda$ between 1 and 10 the forget drift is 4.4--5.5 times the retain drift. Without protection, 83\% of the penalty comes from the orthogonal term, so the unprotected update moves the layers mostly outside the forget subspace; with protection the mean term dominates (median share 76\%).
```
