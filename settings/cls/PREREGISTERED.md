# CIFAR-100 neighbour experiment: pre-registration

Written 2026-12-22, before any CIFAR-100 unlearning run exists. Do not edit after the first
`cls.*` main result has been produced; record any change as a new dated section.

- **Forget class:** `maple_tree` (CIFAR-100 fine label 47).
- **Neighbours (superclass siblings, `trees`):** `oak_tree`, `palm_tree`, `pine_tree`, `willow_tree`.
  Source: `eval/cls/cifar100_superclasses.json`. `settings/cls/run.py` checks this map against the
  official `cifar-100-python/meta` + `test` label pairs every time it loads the data
  (`verify_superclass_map`), and aborts on mismatch.
- **Other classes:** the remaining 95 fine classes.
- **Metrics (test set, %):** forget acc (lower is better), sibling acc (higher), other acc (higher), test acc on the
  99 retained classes (higher), plus retain acc on the retain training images and forget-train acc
  (`ua = 100 - forget_train_acc`). Per-sibling accuracies are also logged.
- **Primary comparison:** R vs B for rl and salun, seeds 0/1/2, mean ± std; the key quantity is the
  sibling acc drop relative to the base model (`cls.base.ref.s0`) compared with the other-class drop.
- **Hyper-parameters (fixed, no tuning):** trainable set = BARRIER target `fc`; SGD lr 1e-3, momentum
  0.9, wd 5e-4, batch 256, 5 epochs over the forget set; B: λ 1, k 32, percentiles 5/95,
  infinity scale 20; R: α 1 (retain cross-entropy); SalUn mask ratio 0.5.
