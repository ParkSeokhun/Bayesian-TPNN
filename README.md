<div align="center">

# Bayesian-TPNN

**Bayesian Neural Networks for Functional ANOVA Model**

[Seokhun Park](https://parkseokhun.github.io)\*, Choeun Kim\*, Jihu Lee, Yunseop Shin, Insung Kong, Yongdai Kim

*ICLR 2026* · \* equal contribution

[![arXiv](https://img.shields.io/badge/arXiv-2510.00545-b31b1b.svg)](https://arxiv.org/abs/2510.00545)
[![ICLR 2026](https://img.shields.io/badge/ICLR-2026-4b44ce.svg)](https://arxiv.org/abs/2510.00545)
![Python](https://img.shields.io/badge/python-%E2%89%A53.9-3776ab.svg)
![scikit-learn API](https://img.shields.io/badge/API-scikit--learn-f7931e.svg)

<img src="assets/architecture.png" width="420" alt="Bayesian-TPNN: each TPNN unit uses a subset of the inputs; the output is a weighted sum of units">

</div>

---

Bayesian-TPNN is an **interpretable neural network** that splits a prediction into main effects and
interactions (a functional ANOVA decomposition)

$$f(\mathbf{x}) = \sum_{S \subseteq [p]} f_S(\mathbf{x}_S) = f_\emptyset + \sum_j f_j(x_j) + \sum_{j \lt k} f_{jk}(x_j, x_k) + \cdots$$

and learns **which components exist** (including higher-order interactions) together with their shapes, by Bayesian inference.
Unlike ANOVA-TPNN, the components do not have to be specified in advance: the architecture itself is a parameter explored by MCMC.

- 🧩 **Interpretable by construction**: every component $`f_S`$ can be plotted and read directly.
- 🔍 **Automatic component selection**: the importance score of a component is its $`\ell_2`$ norm $`\Vert f_S \Vert_{2,n}`$, which tells you which main effects and interactions matter, including higher-order ones (the package also reports posterior inclusion probabilities).
- 📏 **Uncertainty everywhere**: predictive intervals for $`y`$ and credible bands for every component curve.
- 🧮 **Theory**: posterior consistency of the prediction model and of every component (Theorem 3.2 of the paper).
- 🛠️ **scikit-learn style API**: `fit`, `predict`, `predict_interval`, `main_effect`, `component_importance`.

## How it works

The model is a sum of $`K`$ **TPNN units**, $`f(\mathbf{x}) = \sum_{k=1}^{K} \beta_k \phi(\mathbf{x}\mid\Theta_k)`$ with $`\Theta_k = (S_k, \mathbf{b}_{S_k,k}, \Gamma_{S_k,k})`$.
Each unit is a tensor product of one-dimensional sigmoid-based functions that depends only on a subset $`S_k`$ of the inputs and satisfies the
sum-to-zero condition, so a unit with $`|S_k| = 1`$ is a main effect and a unit with $`|S_k| = 2`$ is a two-way interaction.
Bayesian-TPNN can be seen as an edge-sparse shallow network: $`K`$ is the number of hidden nodes and $`S_k`$ the inputs linked to node $`k`$.

- **Prior**: $`\pi(K) \propto \exp(-C_0 K \log n)`$ for $`K \le K_{\max}`$; $`S_k`$ from a BART-style prior with adding probability $`\alpha_{\text{adding}}(1+\ell)^{-\gamma_{\text{adding}}}`$; $`\beta_k \sim N(0, \sigma_\beta^2)`$, $`b_{j,k} \sim \text{Uniform}(0,1)`$, $`\gamma_{j,k} \sim \text{Gamma}(a_\gamma, b_\gamma)`$, and $`\sigma^2 \sim \text{IG}(v/2, v\lambda/2)`$ for Gaussian regression.
- **MCMC** (Metropolis–Hastings within Gibbs): $`K`$ is updated by adding or removing a unit, where a new variable set is drawn either from the prior (**Random**) or by copying an existing unit and adding one variable (**Stepwise**); each $`S_k`$ is updated by **Adding / Deleting / Changing** a variable; the numeric parameters $`(\mathbf{b}, \Gamma, \beta)`$ by MH with a Langevin proposal; $`\sigma^2`$ by its inverse-gamma full conditional.
- New variables are proposed with a probability $`p_{\text{input}}`$, uniform or proportional to a pretrained feature importance, which helps the sampler find higher-order interactions.

<p align="center">
  <img src="assets/structure_learning.png" width="820" alt="The architecture is learned: units and their input variables are updated step by step">
</p>

## Installation

```bash
git clone https://github.com/ParkSeokhun/Bayesian-TPNN.git
cd Bayesian-TPNN
pip install -e .            # or: pip install -e ".[examples]" for the notebooks
```

Requirements: Python ≥ 3.9, numpy, scipy, scikit-learn (matplotlib and pandas for the examples).

## Quick start

Run the bundled example on a CPU:

```bash
python examples/quickstart.py
```

It recovers the true components (x0, x1, x2 and the x0 × x2 interaction) and saves a plot of the main effects:

```text
test RMSE               : 0.549  (noise sd = 0.5)
95% interval coverage   : 0.960

component   inclusion probability
x0          1.00
x0 x x2     1.00
x2          1.00
x1          1.00
x3          0.38
x3 x x4     0.14
```

or use the estimator directly:

```python
from bayesian_tpnn import BayesianTPNNRegressor, BayesianTPNNClassifier

model = BayesianTPNNRegressor(n_units=100, max_depth=2, n_iter=4000, burn_in=2000, thin=10, random_state=0)
model.fit(X_train, y_train)

mean, std = model.predict(X_test, return_std=True)        # posterior predictive mean / std
lower, upper = model.predict_interval(X_test, level=0.95)  # 95% predictive interval

model.component_importance(X_train)        # [{'component': (0,), 'inclusion': 1.0, 'l2': ...}, ...]
grid, f0, lo, hi = model.main_effect(0, X_ref=X_train)      # main effect of x_0 with 95% band
draws = model.component_samples(X_test, (0, 2))            # posterior draws of the (x_0, x_2) interaction

clf = BayesianTPNNClassifier(n_units=100, max_depth=2).fit(X_train, y_train)   # binary labels
prob = clf.predict_proba(X_test)[:, 1]
```

## Results

The numbers below are copied from the paper (arXiv:2510.00545).

**Prediction performance on real datasets** (Table 1 of the paper). RMSE ↓ for regression, AUROC ↑ for
classification; averages with standard errors in parentheses; best result in **bold** as in the paper.

| Dataset | Measure | Bayesian-TPNN | ANOVA-TPNN | NAM | Linear | XGB | BART | mBNN |
|---|---|---|---|---|---|---|---|---|
| Abalone | RMSE ↓ | 2.053 (0.26) | **2.051** (0.21) | 2.062 (0.23) | 2.244 (0.22) | 2.157 (0.24) | 2.197 (0.26) | 2.081 (0.24) |
| Boston | RMSE ↓ | **3.654** (0.49) | 3.671 (0.56) | 3.832 (0.67) | 5.892 (0.77) | 4.130 (0.56) | 4.073 (0.67) | 4.277 (0.51) |
| Mpg | RMSE ↓ | **2.386** (0.41) | 2.623 (0.38) | 2.755 (0.41) | 3.748 (0.41) | 2.531 (0.26) | 2.699 (0.43) | 2.897 (0.42) |
| Servo | RMSE ↓ | 0.351 (0.02) | 0.594 (0.04) | 0.802 (0.04) | 1.117 (0.04) | 0.314 (0.04) | 0.342 (0.04) | **0.301** (0.04) |
| Fico | AUROC ↑ | 0.793 (0.009) | **0.802** (0.008) | 0.764 (0.019) | 0.690 (0.010) | 0.793 (0.009) | 0.701 (0.015) | 0.740 (0.008) |
| Breast | AUROC ↑ | 0.998 (0.001) | **0.998** (0.001) | 0.976 (0.003) | 0.922 (0.010) | 0.995 (0.002) | 0.977 (0.006) | 0.978 (0.002) |
| Churn | AUROC ↑ | **0.849** (0.008) | 0.848 (0.006) | 0.835 (0.008) | 0.720 (0.002) | 0.848 (0.006) | 0.835 (0.008) | 0.833 (0.008) |
| Madelon | AUROC ↑ | 0.854 (0.013) | 0.587 (0.013) | 0.644 (0.005) | 0.548 (0.011) | **0.884** (0.006) | 0.751 (0.011) | 0.650 (0.018) |

Bayesian-TPNN, ANOVA-TPNN, NAM and Linear are interpretable models; XGB, BART and mBNN are black-box models.
On Madelon ($`p = 500`$) Bayesian-TPNN is far ahead of the other interpretable models; its most important component
there is a 4th-order interaction (Table 4 of the paper), which the paper links to its ability to capture higher-order interactions.
Uncertainty quantification (CRPS, NLL, ECE) against BART and mBNN is reported in Table 2 of the paper.

**Component selection on synthetic data** (Table 3 of the paper). AUROC of the importance scores
$`\Vert f_S \Vert_{2,n}`$ for recovering the true components of each order, on the three test functions
$`f^{(1)}, f^{(2)}, f^{(3)}`$ with $`p = 50`$ inputs; standard errors in parentheses.
ANOVA-T²PNN and NA²M only model components up to order 2.

| True model | Order | Bayesian-TPNN | ANOVA-T²PNN | NA²M |
|---|---|---|---|---|
| $`f^{(1)}`$ | 1 | **1.000** (0.000) | 0.999 (0.001) | 0.528 (0.023) |
| | 2 | **1.000** (0.000) | 0.978 (0.007) | 0.508 (0.024) |
| | 3 | **0.740** (0.022) | — | — |
| $`f^{(2)}`$ | 1 | 0.831 (0.008) | **0.859** (0.010) | 0.417 (0.015) |
| | 2 | **0.985** (0.003) | 0.949 (0.003) | 0.838 (0.009) |
| | 3 | **0.966** (0.018) | — | — |
| $`f^{(3)}`$ | 1 | **1.000** (0.000) | 0.781 (0.021) | 0.522 (0.011) |
| | 2 | **0.922** (0.019) | 0.704 (0.007) | 0.542 (0.017) |
| | 3 | **0.661** (0.022) | — | — |

### Example notebooks (toy data, not paper experiments)

The figures and numbers in this subsection come from the example notebooks of this repository on toy problems.
They illustrate the API and are **not** results of the paper.

**Synthetic regression** ([`examples/01_regression.ipynb`](examples/01_regression.ipynb)).
Six features, of which only $`x_0, x_1, x_2`$ matter, with an $`x_0 \times x_2`$ interaction.
The estimated main effects follow the true curves, and the irrelevant $`x_3`$ is shrunk to zero.

<p align="center"><img src="assets/main_effects.png" width="900" alt="Estimated main effects with 95% credible bands against the true curves"></p>

<p align="center"><img src="assets/interaction.png" width="520" alt="Estimated x0-x2 interaction next to the true interaction"></p>

| metric (notebook run) | value |
|---|---|
| test RMSE (noise sd = 0.5) | 0.549 |
| RMSE to the true function | 0.218 |
| coverage of the 95% predictive interval | 0.917 |
| posterior mean of σ (true 0.5) | 0.511 |

**Breast-cancer classification** ([`examples/02_classification.ipynb`](examples/02_classification.ipynb)).
Test AUROC 0.981 on the scikit-learn breast-cancer data. The four most important main effects on the logit scale, with 95% credible bands:

<p align="center"><img src="assets/classification.png" width="900" alt="Main effects of the four most important features on the logit scale"></p>

## Examples

| file | content |
|---|---|
| [`examples/quickstart.py`](examples/quickstart.py) | short script: fit, test error, selected components, main-effect plot |
| [`examples/01_regression.ipynb`](examples/01_regression.ipynb) | synthetic data with known components: accuracy, interval coverage, component selection, main effects and interaction vs. truth |
| [`examples/02_classification.ipynb`](examples/02_classification.ipynb) | breast-cancer data: AUROC, uncertainty of predicted probabilities, selected components, main effects on the logit scale |

## Main arguments

| argument | default | meaning |
|---|---|---|
| `n_units` | 100 | $`K_{\max}`$, the maximum number of units (the prior on $`K`$ selects how many are active) |
| `max_depth` | 3 | cap on the interaction order of a unit (an implementation option; the prior in the paper allows any order) |
| `n_iter`, `burn_in`, `thin` | 4000, 2000, 10 | MCMC length, burn-in, thinning of the kept draws |
| `scaler` | `"quantile"` | map each feature to [0, 1]: `"quantile"`, `"minmax"` or `"identity"` |
| `feature_weight` | `"uniform"` | $`p_{\text{input}}`$, the variable proposal weights: `"uniform"`, `"gb"` (scikit-learn gradient-boosting importances; the paper uses XGB importances or global SHAP values of a DNN) or an array |
| `random_state` | None | random number generator of the MCMC |

Other sampler hyper-parameters are passed as keyword arguments, e.g. `BayesianTPNNRegressor(var_height=0.5)`;
see `bayesian_tpnn.default_config("reg")` for the full list. The main ones:

| key | default | meaning |
|---|---|---|
| `c0` | 0.01 | $`C_0`$ in the prior $`\pi(K) \propto \exp(-C_0 K \log n)`$ (larger = fewer units) |
| `var_height` | 0.1 | prior of the unit heights, $`\beta_k \sim N(0, \sigma_\beta^2)`$ with $`\sigma_\beta^2`$ = `var_height / n_units` |
| `gamma_shape`, `gamma_scale` | 2, 0.01 | $`a_\gamma`$, $`b_\gamma`$ of the prior $`\gamma_{j,k} \sim \text{Gamma}(a_\gamma, b_\gamma)`$ (shape, scale) |
| `alpha`, `gamma` | 0.95, 2 | $`\alpha_{\text{adding}}`$, $`\gamma_{\text{adding}}`$ of the prior on $`S_k`$ |
| `add_prob`, `del_prob`, `change_prob` | 0.28, 0.28, 0.44 | $`q_{\text{add}}, q_{\text{delete}}, q_{\text{change}}`$ of the structure moves |
| `M` | 1 | weight of the **Random** proposal, chosen with probability $`M/(M+K)`$ |

These are package defaults; tune them for your data.

Inputs are mapped to [0, 1] with a quantile transform by default (as in the paper, which transforms continuous inputs to their marginal ranks), so the estimated curves are
monotone reparametrisations of the curves in the original feature scale; use `scaler="minmax"`
or `scaler="identity"` when the original scale matters.

## Repository layout

```
bayesian_tpnn/
  estimator.py   scikit-learn style interface (fit / predict / components)
  core/          MCMC sampler (TPNNS ensemble of TPNN units)
examples/        quick-start script and example notebooks
assets/          figures used in this README
```

## Related

- [ANOVA-TPNN](https://github.com/ParkSeokhun/ANOVA-TPNN): Tensor Product Neural Networks for Functional ANOVA Model (ICML 2025), the non-Bayesian counterpart that needs the components to be fixed in advance.
- [Bayesian-SPNN](https://github.com/ParkSeokhun/Bayesian-SPNN): a Bayesian functional ANOVA model built from smooth SPNN units.
- [ANOVA-BART](https://github.com/ParkSeokhun/ANOVA-BART): Bayesian additive regression trees for the functional ANOVA model.

## Citation

```bibtex
@inproceedings{park2026bayesian,
  title     = {Bayesian Neural Networks for Functional {ANOVA} Model},
  author    = {Park, Seokhun and Kim, Choeun and Lee, Jihu and Shin, Yunseop and Kong, Insung and Kim, Yongdai},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026}
}
```
