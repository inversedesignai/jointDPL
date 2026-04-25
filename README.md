# joint-DPL

**Joint Dynamic Programming with Latent Learning** — a framework note extending the joint-DP co-design machinery of [`BFIMGaussian`](https://github.com/inversedesignai/BFIMGaussian) to handle simultaneous discovery and inference of unknown latent variables.

This is a working document, not a finished paper. It states the framework, the basic difficulty, available formalisms, open problems, and naming options.

---

## 1. Context: from joint-DP to joint-DPL

The companion paper [*Adaptive Sensing beyond Non-Adaptive Information Limits*](https://github.com/inversedesignai/BFIMGaussian) develops **joint dynamic programming** (joint-DP), a two-level optimization framework for sensor co-design:

- **Outer.** Optimize the physical hardware geometry `c` (e.g., a 90,000-pixel permittivity distribution).
- **Inner.** Solve a Bellman recursion for the optimal adaptive measurement policy `π` on a belief over the unknown state `x`, under a fully specified likelihood `p(y | x, s, c)`.

Joint-DP assumes the model `p(y | x, s, c)` is known up to the hardware parameter `c`. Its key claim is that hardware and policy must be co-designed, not designed serially, and that this co-design is made tractable by sharp-max differentiable dynamic programming with the envelope theorem as the exactness certificate.

**joint-DPL** generalizes joint-DP one level outward, lifting the fixed-model assumption. The model `M` is itself an unknown — possibly its parameters, possibly its functional form, possibly the very *existence* of certain latent variables. The framework now jointly optimizes over `(c, π, M)` and infers `(x, latent-of-M)` from data, with adaptive measurements selected by a Bellman recursion.

A short, alternative, more philosophically-loaded name is **self-modeling joint-DP**: a co-design framework that explicitly accounts for the system's belief about its own model.

This document develops the framework conceptually and lays out research questions; the formal mathematics and case studies are deferred to a future paper.

---

## 2. The basic difficulty

The joint-DP framework does **parametric** Bayesian inference cleanly: when a latent has known type but unknown value (e.g., a calibration drift parameter), augmenting the belief space with that latent and folding it into the joint-DP machinery is straightforward — the Bellman recursion still applies on the augmented belief, the envelope-theorem outer gradient is unchanged, and the rung 1–4 hierarchy of the companion paper extends directly.

**Structural** SID is fundamentally harder. Here the question is not *what value* an unknown latent takes, but *whether a latent exists at all*, *what kind of variable it is*, and *what dynamics it follows*. Examples include:

- The detector has a memory effect we did not model. Maybe a dead time, maybe an after-pulsing tail, maybe a slow temperature drift.
- The hidden state `x` is not actually static — it drifts under unmodeled stochastic dynamics.
- The likelihood `p(y | x, s, c)` is wrong in a region of `x` we have not probed.
- The hardware has fabrication-induced biases the design model does not capture.

A central obstruction is the no-free-lunch / Solomonoff / Knightian-uncertainty principle: you cannot bound how much your model is wrong without bounding the class of possible truths. Genuine "model discovery from nothing" is not a well-posed Bayesian problem.

The realistic engineering goal is more modest: **detect that the current model is wrong, then expand it from a structured catalog**. The frameworks below all formalize some version of this.

---

## 3. Available formalisms

In increasing flexibility (and increasing distance from the joint-DP rigor of the companion paper):

### 3.1. Bayesian model selection over a finite candidate class

Maintain a finite set of candidate models `{M_1, ..., M_R}` differing in their latent structure (one with a drift latent, one without; one with a dead-time latent, one without; …). The belief becomes a joint distribution

```
b(x, θ_M, M)  =  p(x, θ_M, M | y_{1:k}, s_{1:k}, c)
```

where `M` is the model index. Bayesian update propagates posterior probability across models.

- **Joint-DPL fit.** Clean. The belief is a finite mixture over models; the Bellman recursion factors over models. Reward can include model discrimination: `Φ = -Var(x | b_K) - λ · H(M | b_K)`, encouraging the policy to disambiguate models.
- **What you must commit to.** A pre-specified catalog of candidate latent structures. You can only discover latents you have enumerated.
- **When useful.** When physics gives a small set of plausible model variants (e.g., "noise is either 1/f or white," "detector either has dead time or doesn't").

### 3.2. Bayesian nonparametric latents

Use a nonparametric prior whose dimension grows as data demands:

- **Indian Buffet Process (IBP)** — prior over binary latent feature matrices with unbounded number of features.
- **Infinite HMM (HDP-HMM)** — prior over hidden Markov chains with unbounded number of states.
- **Gaussian Process Latent Variable Model (GP-LVM)** — nonparametric latent space with continuous dimension.
- **Dirichlet Process mixtures** — clustering with unbounded number of clusters.

- **Joint-DPL fit.** Difficult. The belief representation is over an unbounded-dimension latent space; the Markov chain over beliefs is intractable; standard inference is MCMC, not closed-form filtering. Doesn't fit the companion paper's belief-state Bellman recursion cleanly. Requires moving to a particle-filter or variational-Bayes inner solver.
- **When useful.** When the structure of the latent (dim, modality count, type) is genuinely unknown a priori.
- **Cost.** Significant — typically replaces the closed-form Bayesian filter with a sampling-based one.

### 3.3. Residual-driven model expansion (Box–Jenkins style)

Iterative procedure:

1. Fit current model to data so far.
2. Compute residuals `r_k = y_k - E[y_k | x̂_k, s_k, c, θ̂]`.
3. Run diagnostic tests on residuals: autocorrelation, normality, structural breaks, partial-autocorrelation, etc.
4. If diagnostics fail → propose a new latent from a structured catalog (autoregressive, moving-average, drift, jump, dead-time, hysteresis, ...) and re-fit.
5. Repeat.

- **Joint-DPL fit.** Loose. The framework runs under model `M_t` until diagnostics flag misspecification, at which point we re-derive the augmented model `M_{t+1}` and resume. The "discovery" step is offline; only the inference within each model is joint-DPL.
- **Where it shines.** Time-series-like sensors (drifting calibration, slow trends, seasonal effects). The Box–Jenkins ARIMA tradition is the canonical instance.

### 3.4. Symbolic regression and equation discovery

Discover the functional form of the dynamics from data, not just parameters of an assumed form:

- **SINDy** (Sparse Identification of Nonlinear Dynamics) — sparse regression over a dictionary of candidate functional forms.
- **Symbolic regression / genetic programming** — search the space of mathematical expressions.
- **Universal differential equations** — hybrid models where part of the dynamics is parametric and part is a learned NN, then sparsified to extract symbolic form.
- **Active SINDy** — choose actions to maximize discrimination between candidate sparse models.

- **Joint-DPL fit.** Active SINDy is the closest existing instance of joint-DPL applied to structural SID. The "model" is a sparse vector in a dictionary, and the Bellman recursion can be over `(x, sparse-model-index)`. Practical only when the dictionary is well-chosen.
- **Use case.** Discovering hidden dynamical equations governing a sensor's drift or the latent dynamics of `x` itself.

### 3.5. Causal / structural discovery

Discover that a latent is needed by detecting it in causal-graph terms:

- **Granger causality / transfer entropy** — does past `s_k` predict future `y_k` beyond what current `x` says? If yes, there is a missing latent.
- **PC algorithm, FCI** — score-based and constraint-based causal discovery from data.
- **Score-based methods on latent graph structure** — Bayesian model averaging over candidate DAGs.

- **Joint-DPL fit.** External to the framework. Used to flag when the model is structurally wrong; the framework then needs to be re-instantiated under the expanded model.

### 3.6. Neural representation learning

Use deep models — autoencoders, RNNs, neural ODEs, latent-variable models — to learn unknown latent structure end-to-end from data:

- **Variational autoencoders (VAEs)** with sequential latent dynamics.
- **Neural ordinary differential equations.**
- **World models / transformer-based dynamics learning.**

- **Joint-DPL fit.** Forces the framework into the NN branch of the companion paper's §5. The closed-form Bayesian filter is replaced by an encoder; the prescribed-policy / envelope-theorem rigor is lost. The hardware-light pathology becomes a real risk.
- **Use case.** When you have a lot of data, no physics-derived prior on the latent, and are willing to give up the framework's structural guarantees.

### 3.7. Long-correlation noise: finite-mode OU approximation

For 1/f noise / fractional Brownian motion / power-law-correlated processes, the latent state is *in principle* infinite-dimensional. The clean joint-DPL-compatible workaround is to truncate the latent into a finite Markov approximation:

```
n(t)  ≈  Σ_{i=1}^{N_modes} σ_i · OU(τ_i)(t),
```

with `τ_i` log-spaced over six decades, `N_modes = 5–10`. Augment the belief by these mode amplitudes. The augmented belief is finite-dim and Markov, and the joint-DP machinery applies verbatim.

This is the dominant approach in qubit metrology — see e.g., Cywiński's filter-function formalism, which is operationally a finite-OU truncation.

---

## 4. A practical layered approach

For an engineering joint-DPL system that is robust against unknown latents:

1. **Start with the smallest plausible model.** Run joint-DP under it.
2. **Wrap with continual diagnostics.** Periodically test residuals against a panel of misspecification tests (autocorrelation, normality, predictive log-likelihood drop). Detection is the cheap part.
3. **Maintain a small catalog of known model expansions.** When diagnostics fail, switch to the next-larger model in the catalog and re-run joint-DP. This is layer 3.1: finite Bayesian model selection.
4. **Reserve nonparametric / NN methods (3.2, 3.6) for the case where the catalog is exhausted but data still fail diagnostics.** This is the genuinely-discovery regime; expect to lose framework rigor and pay much more compute.

This layered approach acknowledges that pure "from-scratch latent discovery" is hard, while still providing a principled escalation path when needed.

---

## 5. Specific open problems for joint-DPL

These are the questions joint-DPL needs to answer to become a fully-developed framework analogous to joint-DP:

1. **Active model discrimination with hardware co-design.** The outer geometry `c` could be co-designed not just for inference but for *model identifiability*: choose `c` so that candidate models produce maximally distinguishable observations under any reasonable policy. This is OED for structural identification embedded in inverse design. To my knowledge, no one has formalized this yet.

2. **Closed-form Bellman recursion under nonparametric latents.** Given the difficulty of doing exact filtering over unbounded-dim latents, can we identify special structural conditions (e.g., conjugate priors, exchangeable likelihood) under which the inner DP collapses to a finite recursion even in the nonparametric case? The PBVI literature has analogs of this for finite-state POMDPs but not for latent-discovery POMDPs.

3. **Information-bottleneck criteria for model expansion.** Use minimum-description-length to decide *when* to expand the latent dimension. The criterion would be a regularizer on the augmented Bellman objective, penalizing latent-dim. This bridges Bayesian model selection with classical SID.

4. **Robust joint-DPL under model-class uncertainty.** Replace the reward `Φ` with `min_{M ∈ 𝓜} Φ_M`, a worst-case reward over a model-class uncertainty set. The Bellman recursion and envelope theorem extend to this min-max formulation at the cost of a saddle-point inner solve. Gives provable robustness against model misspecification.

5. **Trilevel envelope theorem.** Extend the sharp-max differentiable-DP machinery to the three-level `(M, c, π)` hierarchy. The outer model index `M` may be discrete (model-class enumeration) or continuous (model-class parameterized by a vector); each requires different gradient structure.

6. **Diagnostic-triggered model switching.** Develop a principled criterion for when to expand `M` from a catalog. Post-hoc Bayes factors are one option; sequential hypothesis testing on residuals is another; a Bayesian-decision-theoretic criterion that weighs expansion cost against expected information gain is the cleanest.

7. **Joint-DPL with active calibration.** Augment the action space with "calibration / reference" actions that re-anchor the latent state to a known value. The outer geometry is co-designed with a policy that decides *when* to calibrate vs. *when* to sense. The Bellman optimization picks the calibration cadence based on drift rate vs. measurement cost.

8. **Long-memory dynamics in the hidden state.** For dynamic `x` with long-correlation memory (e.g., in tracking applications with 1/f drift), develop the analog of finite-OU truncation that's compatible with the joint-DPL belief representation. This generalizes the rung 4 EKF surrogate to non-Markov dynamics.

---

## 6. Naming candidates

Three substantive names emerged during development:

### *joint-DPL* (Joint Dynamic Programming with Latent learning)

Reading: parallel extension of the existing *joint-DP*. The "L" denotes both the latent variables being inferred and the learning of their structure.

**Pros.** Tightest extension of the existing terminology — minimal cognitive load, easy to introduce ("joint-DP plus an L"). Acronym is clean and pronounceable. Inherits the *joint-DP* readership without re-explaining the framework.

**Cons.** Slight ambiguity — does L mean "learn the latent value" (point-estimate-like) or "discover the latent structure" (structural)? Not fatal; can be defined explicitly.

This is the **default name**.

### *self-modeling joint-DP*

Reading: the system has a model of its own model — a belief over what model is correct, alongside its belief over the state.

**Pros.** Evocative. Captures the philosophical content well: the framework is "aware that it might be wrong about its model" and chooses actions to discover that.

**Cons.** Risks sounding too AI-buzzwordy. "Self-modeling" has been used informally for various adjacent concepts.

This is the **alternative philosophical name**, useful for talks and conceptual papers.

### *structural joint-DP*

Reading: emphasizes that what is being co-designed is now the model *structure* alongside hardware and policy.

**Pros.** Clearly signals the new content (structural learning, not just parametric).

**Cons.** Less compact. "Structural" has many uses in physics that could create cross-talk.

This is the **academic / SID-literature-facing name**, useful when emphasizing the structural-identification angle to a control-theory audience.

---

## 7. Working definition

> **Joint dynamic programming with latent learning (joint-DPL):** simultaneous co-design of the physical geometry `c`, the Bellman-optimal adaptive policy `π`, and the latent-variable structure (and corresponding parameters) of the underlying model, with a belief jointly over `(x, latent-variables-of-current-model, model-class-index)` and a Bellman recursion that selects actions to inform all three. Equivalently, **self-modeling joint-DP**: joint-DP under a model class rather than a fixed model, with the system maintaining and updating a belief over its own model alongside its belief over the unknown state. The hardware co-design is now also model-class-aware: the geometry is selected for model-identifiability and target-estimability simultaneously.

---

## 8. Status

- [x] Conceptual framework drafted.
- [x] Naming converged on *joint-DPL* / *self-modeling joint-DP*.
- [ ] Formal mathematics: extension of envelope theorem + Bellman recursion to the trilevel `(M, c, π)` setting.
- [ ] First case study: probably a quantum sensor with 1/f noise where the noise corner frequency is unknown (joint estimation of flux + noise spectrum).
- [ ] Worked-out connection to existing SID and Bayesian model selection literature.
- [ ] First paper.

---

## 9. References (companion materials)

- Companion paper: [`BFIMGaussian/doc/paper/paper.pdf`](https://github.com/inversedesignai/BFIMGaussian/blob/master/doc/paper/paper.pdf).
- Companion supplement: [`BFIMGaussian/doc/tutorial.pdf`](https://github.com/inversedesignai/BFIMGaussian/blob/master/doc/tutorial.pdf).
- Closed-form Bellman alternatives note: [`BFIMGaussian/doc/bellman_closed_form_alternatives.md`](https://github.com/inversedesignai/BFIMGaussian/blob/master/doc/bellman_closed_form_alternatives.md).
- Option B (NN-FVI) implementation note: [`BFIMGaussian/doc/option_b_end2end_implementation.md`](https://github.com/inversedesignai/BFIMGaussian/blob/master/doc/option_b_end2end_implementation.md).

External literature lines this framework draws on:

- **Active dual control:** Bar-Shalom & Tse (1976) "Dual effect, certainty equivalence, and separation in stochastic control."
- **Active model selection / Bayesian experimental design:** Vanlier, Tiemann, Hilbers, van Riel (2014) "An integrated strategy for prediction uncertainty analysis."
- **Bayesian nonparametric latents:** Ghahramani et al. on infinite HMMs and IBP.
- **SINDy and active SINDy:** Brunton, Proctor, Kutz (2016) "Discovering governing equations from data."
- **Mori–Zwanzig formalism:** Zwanzig (1961), Mori (1965); generalized Langevin equations as reductions of Markov.
- **Filter-function formalism for 1/f noise in qubits:** Cywiński, Lutchyn, Nave, Das Sarma (2008).
