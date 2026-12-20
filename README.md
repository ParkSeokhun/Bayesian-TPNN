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

$$f(\mathbf{x}) = \beta_0 + \sum_j f_j(x_j) + \sum_{j \lt k} f_{jk}(x_j, x_k) + \cdots$$

and learns **which components exist** together with their shapes, by Bayesian inference.

- 🧩 **Interpretable by construction**: every component $f_S$ can be plotted and read directly.
- 🔍 **Automatic component selection**: posterior inclusion probabilities tell you which main effects and interactions matter, including high-order ones.
- 📏 **Uncertainty everywhere**: predictive intervals for $y$ and credible bands for every component curve.
- 🧮 **Theory**: the posterior concentrates around the true function (see the paper).
- 🛠️ **scikit-learn style API**: `fit`, `predict`, `predict_interval`, `main_effect`, `component_importance`.

## How it works

The model is a sum of **TPNN units**. Each unit $\phi(\mathbf{x}\mid\Theta_k)$ is a small tensor-product network
that depends only on a subset $S_k$ of the inputs, so a unit with $|S_k| = 1$ is a main effect and a unit with
$|S_k| = 2$ is a two-way interaction. The number of units, their variable sets, basis parameters and heights
are all sampled by MCMC: structure moves add, delete or change the variables of a unit, so the architecture
itself is learned.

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

Run the bundled example (about 1–2 minutes on a laptop CPU):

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

**Synthetic regression** ([`examples/01_regression.ipynb`](examples/01_regression.ipynb)).
Six features, of which only $x_0, x_1, x_2$ matter, with an $x_0 \times x_2$ interaction.
The estimated main effects follow the true curves, and the irrelevant $x_3$ is shrunk to zero.

<p align="center"><img src="assets/main_effects.png" width="900" alt="Estimated main effects with 95% credible bands against the true curves"></p>

<p align="center"><img src="assets/interaction.png" width="520" alt="Estimated x0-x2 interaction next to the true interaction"></p>

| metric | value |
|---|---|
| test RMSE (noise sd = 0.5) | 0.549 |
| RMSE to the true function | 0.218 |
| coverage of the 95% predictive interval | 0.917 |
| posterior mean of σ (true 0.5) | 0.511 |

**Breast-cancer classification** ([`examples/02_classification.ipynb`](examples/02_classification.ipynb)).
Test AUROC 0.981. The four most important main effects on the logit scale, with 95% credible bands:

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
| `n_units` | 100 | maximum number of units K (the spike-and-slab prior selects the active ones) |
| `max_depth` | 3 | maximum interaction order of a unit |
| `n_iter`, `burn_in`, `thin` | 4000, 2000, 10 | MCMC length, burn-in, thinning of the kept draws |
| `scaler` | `"quantile"` | map each feature to [0, 1]: `"quantile"`, `"minmax"` or `"identity"` |
| `feature_weight` | `"uniform"` | variable proposal weights: `"uniform"`, `"gb"` (gradient-boosting importances) or an array |
| `random_state` | None | seed of the MCMC |

Other sampler hyper-parameters are passed as keyword arguments, e.g. `BayesianTPNNRegressor(var_height=0.5)`;
see `bayesian_tpnn.default_config("reg")` for the full list. The main ones:

| key | default | meaning |
|---|---|---|
| `c0` | 0.01 | sparsity of the spike-and-slab prior on the units (larger = fewer units) |
| `var_height` | 0.1 | prior variance of the unit heights, β_k ~ N(0, var_height / K) |
| `gamma_shape`, `gamma_scale` | 2, 0.01 | Gamma prior on the basis bandwidths |

Inputs are mapped to [0, 1] with a quantile transform by default, so the estimated curves are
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

- [ANOVA-TPNN](https://github.com/ParkSeokhun/ANOVA-TPNN): Tensor Product Neural Networks for Functional ANOVA Model (ICML 2025), the frequentist counterpart.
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
