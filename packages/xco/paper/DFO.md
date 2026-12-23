# Paired DFO in XCO

DFO means **derivative-free optimization**. `paired-dfo` is our name for a
normalized, two-sided Gaussian random-search update. The implementation is a
variant of basic random search (BRS). It does not implement the published ARS
algorithm verbatim.

## Citation and wording for the paper

> We optimize policy parameters using a variant of two-sided Gaussian random
> search (Mania, Guy and Recht, 2018, §2, equation 2). We evaluate each pair of
> opposite perturbations on the same routing instance, normalize the vector of
> paired improvements by its Euclidean norm and return a running average of the
> iterates. This use of opposite perturbations is also called antithetic sampling
> in evolution strategies (Salimans et al., 2017, §2.1).

* [Mania, Guy and Recht (NeurIPS 2018), published paper](https://proceedings.neurips.cc/paper_files/paper/2018/file/7634ea65a4e6d9041cfd3f7de18e334a-Paper.pdf).
  Section 2 gives the paired random direction. Section 3, Algorithm 1 gives
  ARS, whose V1 normalization uses the standard deviation of returns. The
  [earlier preprint](https://arxiv.org/abs/1803.07055v1) numbers the algorithms differently.
* [Salimans et al. (2017), §2.1](https://arxiv.org/abs/1703.03864) discusses
  antithetic Gaussian perturbations. XCO does not use their rank transformation.
* [BibTeX](dfo.bib). Neither reference is the source of the XCO tree,
  predicate discovery, residual parameterization, schedule or exact normalization.

## Update used in the paper code

Let $z_i$ be independent standard Gaussian directions and $I_i$ fresh
independent training instances. For each of the 64 directions, run one greedy
construction for each sign, using the same $I_i$ for both signs:

$$
C_i^\pm=C(I_i;\theta_t\pm\sigma_t S z_i),\quad
 g_i=C_i^- - C_i^+,\quad
\theta_{t+1}=\theta_t+\eta_t S\sum_i\frac{g_i}{\lVert g\rVert_2}z_i.
$$

Here $S$ denotes the coordinate scales in the optimized space. Positive $g_i$
favors the plus direction for a minimization problem. If all differences are
zero, the data-dependent step is zero. This normalization sets the length
of the **gap vector**, not the length of the resulting parameter step. It
is not an unbiased finite-difference gradient estimator. No top-direction
filter, elite selection or best-checkpoint selection is applied.

For VRPTW, use the signed difference in vehicle count when the fleets differ.
When they match, use $0.32\tanh((C_i^- - C_i^+)/40)$ with distance costs.
Normalize the resulting vector once per batch.

In each 2,000-update stage let $d_t=1-0.86t/2000$, starting at $t=1$.
The parent uses the task's per-coordinate scales, $\sigma_t=0.26d_t$ and
$\eta_t=0.037d_t$. The second stage operates on shared and local residual
coordinates with $S=I$, $\sigma_t=0.085d_t$ and $\eta_t=0.012d_t$; the decoder
applies the task's scales. Local residuals are divided by $1+2(0.05)\eta_t$
after the update. Each stage averages the resulting iterates using
$\bar\theta_t=\bar\theta_{t-1}+\max(0.025,1/t)(\theta_t-\bar\theta_{t-1})$.
The parent average initializes the next stage. Branches inherit both the
parameters and the running average.

See [`_paired`, `_warm_start` and `_specialize`](../src/xco/tree.py),
[`normalized_gap`](../src/xco/optim.py), and [`_advantage`](../src/xco/vrptw.py).
The standalone `paired_dfo` helper in `optim.py` is for the generic trainer;
its hyperparameters differ from the paper loop.
