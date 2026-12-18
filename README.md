# Neural Factor Resonance (NFR)

**A closed AI-assisted research investigation into factor-related representations in a frozen language model, with reusable lessons for activation measurement and experimental design.**

Status: **closed research line — no material factorization advantage established.**

## Why publish a negative result?

We asked whether a pretrained language model could make partial properties of the factors of a semiprime more accessible, without prescribing a conventional factoring algorithm. The motivating idea was that an internal representation could support a cheaper downstream computation even when the model did not explicitly output either factor.

The experiments did not establish that advantage. We report the negative outcomes, the measurement problems encountered, and the methodological lessons rather than selecting a favorable result after the fact. The most useful outcome was learning how easily the measurement operator and the choice of baseline can affect conclusions about internal representations.

This is an AI-assisted research note, not a peer-reviewed paper, a claim of priority, a new factoring algorithm, or a cryptographic attack.

## Scientific scope

The experimental model was a locally pinned Qwen2.5-1.5B-Instruct, with three randomly initialized architectural controls (seeds 101, 102, 103). Model weights were frozen during the representation experiments. We distinguished:

- **Q-DECODE:** can a bounded readout recover a target property more effectively than appropriate input-only and mathematical controls?
- **Q-CAUSE:** does the model causally use the representation for the relevant behavior?
- **Q-COMP:** is there a net computational advantage at matched accuracy and coverage?

Only parts of Q-DECODE were adjudicated. Since N = p*q already determines its factors, decodability is not creation of information. Neither causal use nor net computational benefit was established.

## 1. Outcome of the investigation

| Experiment | Status | Interpretation |
| --- | --- | --- |
| NFR-01 / S20 | S20_SCREEN_NEGATIVE_CLOSED | Contextual bit readout lost to geometry (0.70626 vs 0.66327 nats/bit); the 14-product screen did not justify S24. |
| NFR-02 | NO_MATERIAL_TASK_EFFECT_UNDER_DESIGN | The specified factoring instruction did not produce the required representational improvement over matched prompts. This is not a test of every possible instruction. |
| NFR-03A | Incomplete, invalid closure | Generation-limited responses and an interrupted execution prevented scientific adjudication. This is not a demonstration of inability to factor. |
| NFR-QLOC-01 | EXPLORATORY_NO_GO | On reused historical validation data, approximate factor location showed some favorable descriptive contrasts; contextual readout did not beat the full-sequence embedding control. |
| NFR-QMOD-01 | NO_MATERIAL_SIGNAL_UNDER_DESIGN | A prospective, factor-disjoint evaluation excluded the predeclared material modular improvement for both contextual and embedding routes. |

These are different tasks and populations, not five independent replications of a single hypothesis. We did not open S24.

## 2. Secondary result: shape dependence of hidden-state measurements

In a small instrumental test, two fixed inputs were evaluated under different tensor shapes. The model was in evaluation mode, with bfloat16 execution. Stored values were converted to float32 for analysis. The original componentwise criterion was

```
abs(a - b) <= 0.01 + 0.01 * abs(b)
```

The initial comparison changed both padding length and batch size. Across the four contextual layers and two inputs, 4,148 of 12,288 components failed the criterion (33.76%), despite the minimum observed contextual cosine similarity being approximately 0.999910. The embedding-layer comparisons were exact. Eight of ten input/layer comparisons failed the componentwise criterion.

A subsequent controlled design varied sequence padding at a fixed batch size and batch size at fixed sequence length. Both changes were individually sufficient to produce differences under the tested configurations.

| Contrast | Components outside tolerance (of 12,288) | MATH-only SDPA |
| --- | ---: | ---: |
| Padding, single input | 4,372 | 4,542 |
| Padding, batched input | 3,902 | 4,155 |
| Batch size, unpadded | 4,109 | 4,109 |
| Batch size, padded | 4,052 | 4,038 |
| Original diagonal contrast | 4,148 | 4,296 |

The MATH-only intervention was verified at the SDPA call boundary (336 calls). It had mixed effects and did not eliminate shape dependence; both unpadded shapes reproduced their historical activations exactly. Individual GPU kernels were not traced, and the effect of changing model precision was not established. We preserved an erratum correcting an inaccurate causal statement in the original backend adjudication.

**Practical implication:** high cosine similarity is not a sufficient guarantee of componentwise agreement at a specified tolerance. Whether a difference matters depends on the downstream use and metric. These two-input measurements are not evidence of a universal defect, semantic padding error, or change in model behavior. We do not claim discovery of floating-point shape dependence.

### A fixed measurement operator

Instead of weakening the original failed tolerance, we adopted a different, explicitly scoped measurement operator: fixed 1 x 32 tensors, right padding, verified attention masks and token positions, BF16, deterministic evaluation without cache or TF32, MATH-only SDPA, one resident model at a time.

The subsequent S16 admission recorded 152 forward calls, 760 hook/native checks, 8 within-session and 12 cross-session repeat checks, and 4,256 verified SDPA calls. Exact parity passed for the fixed operator. The original cross-shape failure remained a failure; the resource planning gate at that stage remained blocked, and later experiments required their own admissions.

## 3. Secondary result: equal feature dimension does not imply equal readout access

The C04 control used masked embeddings from the full input sequence, flattened together with its mask and projected to 64 features. The primary contextual readout in the later experiments used a 1,536-dimensional state from the last numeric token of layer 28, projected to 64 features.

For a fixed-length, fixed-prompt sequence of individual decimal digit tokens, a linear readout of C04 has the form

```
score_r(N) = b_r + sum_j f_{r,j}(digit_j)
```

with the common mathematical prior added where applicable. Projection and affine standardization do not introduce multiplicative interactions between digits. This is a restricted position-specific categorical model; it does not require the embedding table to contain a factoring mechanism. It follows algebraically from the readout, rather than from a new fitting experiment.

Consequently, a better C04 score does not establish that contextual processing destroys factor-related information. The two readouts have different explicit positional access, even though their output dimension is the same. Likewise, preserving angular geometry under a random projection does not guarantee preservation of every target-relevant direction.

**Practical implication:** when comparing embeddings with contextual states, match spatial access and readout capacity when the causal question requires it; include an appropriate positional categorical baseline. Higher-capacity probes require corresponding input-only controls, otherwise the probe itself may learn the task.

## 4. A retrospective location signal, not a confirmed factoring benefit

NFR-QLOC reused 120 training and 40 historical validation products from NFR-02. It classified the smaller factor into four contiguous regions of a mathematically admissible prime-candidate list. A normalized rank of 0.4 means approximately 40% of the prescribed candidate ordering lies at or before the true factor; it is not measured factoring time.

| Method | NLL (nats/product) | Mean normalized rank |
| --- | ---: | ---: |
| Geometry C01 | 1.36474 | 0.46552 |
| Combined mathematical C02 | 1.35491 | 0.42867 |
| Full-sequence embeddings C04 | 1.27063 | 0.39785 |
| Qwen contextual | 1.30579 | 0.41096 |

The apparent rank improvement was concentrated in the imbalanced stratum. C04 vs C01 improved rank by 22.30 percentage points there but worsened it by 8.77 points in the balanced stratum. There were only 20 validation products per stratum, and the data had already been used historically. The geometry prior and the fixed within-region ranking rule contribute to these differences. We did not select the favorable subgroup for a follow-up claim.

## 5. Prospective modular experiment

NFR-QMOD studied p mod 5 for N=p*q, p<q. The frozen design used 256 training products, 128 reserved products (64 balanced and 64 imbalanced), and two sentinels. All 772 prime identities were distinct, including within roles. Products had 31 bits; factors came from specified low bands of 15, 16, or 17 bits. This limits identity overlap, not unknown pretraining contamination. All four residue classes were admissible in every held-out product.

The primary loss was categorical negative log likelihood; the secondary endpoint was expected normalized rank of the true prime candidate, using class mass divided by candidate count and a fixed tie rule. C01 counted compatible primes in coarse product bins with modular constraints, without checking exact divisibility of N by candidate primes. It was an approximate mathematical prior, not an exact posterior or factoring-time benchmark.

| Method | NLL | Rank | Accuracy |
| --- | ---: | ---: | ---: |
| C00 uniform per candidate | 1.38767 | 0.50085 | 23.44% |
| C01 geometry/modular | 1.38504 | 0.48486 | 22.66% |
| C02 combined math | 1.41703 | 0.53411 | 24.22% |
| C03 direct input | 1.39213 | 0.51647 | 21.88% |
| C04 embeddings | 1.40514 | 0.47650 | 26.56% |
| C05 random 101 | 1.40799 | 0.50432 | 28.13% |
| C05 random 102 | 1.43711 | 0.55471 | 23.44% |
| C05 random 103 | 1.42343 | 0.51732 | 24.22% |
| C06 permuted training targets | 1.41486 | 0.52901 | 21.09% |
| Qwen contextual | 1.42543 | 0.53443 | 17.97% |

Two predeclared joint routes required gains of at least 0.05 nats and 0.05 normalized rank against all their legitimate controls, positive gains in both strata, and positive one-sided 97.5% Welch lower bounds. To exclude a route, the design used one-sided upper bounds adjusted for 24 endpoint-control contrasts; any upper bound below its required material threshold sufficed to exclude the joint route.

Against C01, contextual NLL gain was -0.04039, with adjusted upper bound +0.00606; embedding NLL gain was -0.02010, with upper bound +0.03303. Both upper bounds are below +0.05. The negative control did not trigger the invalidity gate. Therefore the operational verdict was NO_MATERIAL_SIGNAL_UNDER_DESIGN. This excludes the joint material improvements under the frozen design and its statistical assumptions, not all possible small effects, targets, architectures, or readouts.

Two instrumental closures preceded successful recovery: a GPU admission failure after development and a second failed admission without new loads. Recovery preserved the original corpus and fitted parameters; the final 520 held-out captures completed the originally planned 1,560 captures. Both prediction matrices were sealed before the held-out labels were supplied to the scoring evaluator. Primary and independent numerical evaluations agreed. They share mathematical primitives and the experimental population, so this is not independent external replication.

## 6. Operational lesson: initialization is not marginal inference cost

The S16 fixed-operator primary sessions each executed 35 forward calls:

| Variant | Session wall time (s) | Non-call overhead (s) | Mean call interval (s) |
| --- | ---: | ---: | ---: |
| Qwen | 20.28 | 14.10 | 0.1766 |
| Random 101 | 183.35 | 177.06 | 0.1799 |
| Random 102 | 186.25 | 180.08 | 0.1762 |
| Random 103 | 179.03 | 172.41 | 0.1891 |

Non-call overhead includes initialization and other session work, not an isolated causal measurement of each operation. In this environment the difference in total time was dominated by non-call overhead. Extrapolating the entire short-session cost per call would be misleading. Keep fixed initialization, marginal calls, evaluator work and closure costs separate; report measured consumption separately from conservative budget reservations.

## 7. Evidence and limits of this public package

[evidence.json](evidence.json) contains aggregate extracts of the closed local adjudications, including source SHA-256 identifiers, exact scores, route contrasts and timing summaries. [verify_summary.py](verify_summary.py) checks selected arithmetic and consistency of the public summary using only the Python standard library. Run:

```sh
python verify_summary.py
```

This package exposes aggregate data, not raw activations, original input/label partitions, model weights, executable training or capture operators, or private logs. Source digests identify the retained local records but do not let an external reader verify undisclosed source bytes. The public checker reproduces summary arithmetic and selected verdict consistency checks, not the underlying experiment. No claim of full independent reproducibility from this repository is made. Local records are preserved; further sanitized evidence may be considered under separate authorization.

### Background reading

- Zhou et al., *Pre-trained Large Language Models Use Fourier Features to Compute Addition*, [arXiv:2406.03445](https://arxiv.org/abs/2406.03445). Motivating evidence for arithmetic representations, not factorization.
- Lindsey et al., *On the Biology of a Large Language Model*, [Transformer Circuits (2025)](https://transformer-circuits.pub/2025/attribution-graphs/biology.html). Selected attribution-graph cases illustrate the difference between verbal explanations and internal computations.
- Kleyko et al., *Integer Factorization with Compositional Distributed Representations*, [arXiv:2203.00920](https://arxiv.org/abs/2203.00920). A designed distributed architecture using a supplied candidate-prime memory; distinct from this frozen-LLM study.

These are background references retained from the project's earlier literature review, not a new systematic review or evidence of novelty.

## Final decision

The current experimental line is closed. We did not establish a useful factorization mechanism or a computational advantage. The broader question remains open. Rather than search more layers, seeds, moduli or probe capacities until a favorable result appears, we retain the negative findings and the reusable measurement lessons.

The contribution is methodological: **define the measurement operator, compare against strong and appropriately matched baselines, preserve failed admissions, report negative outcomes, and distinguish accessible information from causal computation and real efficiency.**
