# Methods reference

PositronixLab is a framework for neural-network modularity research. This folder records, per mechanism, which methods exist, what each is for, where it breaks, and what has already been tried, so later work (and the thesis defence) can see why a method was chosen and what the alternatives were.

| File | Contents |
|---|---|
| [METHODS_GUIDE.md](METHODS_GUIDE.md) | Catalogue by mechanism: implemented methods, candidates, when to use each, known limits. |
| [ATTEMPTS_LOG.md](ATTEMPTS_LOG.md) | History of attempts: what was tried, on what, the outcome, and where the evidence is. Append-only. |
| [contrastive_objectives_survey.md](contrastive_objectives_survey.md) | Literature survey (Dec 2026): alignment + uniformity and its successors, soft/multi-positive contrast, anti-collapse on the hypersphere. |

Conventions:

- Add a method to the guide when it is implemented or seriously considered; mark its status (`implemented`, `candidate`, `retired`).
- Every experiment that changes a decision gets an `ATTEMPTS_LOG.md` entry, including negative results. Never delete entries; mark them superseded.
- Point to evidence by path (report, results file) in the application repo that produced it, e.g. `AtlasCompose/paper/md/4_loss_ablation_report.md`.
- Prefer methods with published theory or evidence over new empirical constructions: less to prove.
