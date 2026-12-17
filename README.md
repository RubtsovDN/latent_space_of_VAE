Latent Spaces of Variational Autoencoders
=========================================

This project investigates the latent spaces of Variational Autoencoders
(VAEs) and their extensions using representation analysis and Markov
Chain Monte Carlo (MCMC) methods. Particular attention is given to the
influence of color information on latent space geometry and the ability
of Langevin dynamics to explore learned distributions.

Project Materials
-----------------

- `Project Report <https://github.com/RubtsovDN/latent_space_of_VAE/blob/main/LatentVAE.pdf>`_
- `Presentation <https://github.com/RubtsovDN/latent_space_of_VAE/blob/main/Presentation.pdf>`_
- `Preliminary Experiments (2D and 16D) <https://github.com/RubtsovDN/latent_space_of_VAE/blob/main/vae_latent_mcmc.ipynb>`_
- `Extended Experiments (2D and 3D) <https://github.com/RubtsovDN/latent_space_of_VAE/blob/main/extended_experiments.ipynb>`_

Objectives
----------

The main objective is to understand and compare the geometry,
representation quality and sampling properties of the latent spaces
learned by three generative models:

- Variational Autoencoder (VAE)
- Importance Weighted Autoencoder (IWAE)
- Variational Autoencoder with a Variational Mixture of Posteriors
  prior (VampPrior)

The project addresses the following tasks:

1. Study the theoretical foundations of VAE, IWAE and VampPrior.
2. Train all three models on the Colored MNIST dataset.
3. Investigate and compare the properties of their latent spaces.
4. Apply Langevin dynamics to different latent distributions and
   evaluate sampling performance.

Dataset
-------

The experiments use a modified version of the MNIST dataset.
Each handwritten digit is independently assigned one of six equally
probable colors: red, green, blue, yellow, magenta and cyan.

Color is statistically independent of digit identity. This allows us
to investigate how generative models organize two distinct factors
of variation within a limited latent space.

Grayscale MNIST is additionally used as a control dataset.

Experiments
-----------

Preliminary Experiments
~~~~~~~~~~~~~~~~~~~~~~~

The initial experiments compare 2D and 16D latent spaces and examine
the influence of latent dimensionality on reconstruction quality,
generation and representation learning.

The analysis includes:

- Image reconstruction and independent prior sampling.
- Latent space visualization and PCA projections.
- Comparison of prior and aggregate posterior distributions.
- Latent density estimation.
- Linear interpolation between latent representations.
- Langevin dynamics and sampling diagnostics.

Extended Experiments
~~~~~~~~~~~~~~~~~~~~

The extended experiments investigate whether adding a single latent
coordinate improves the separation of digit identity and color.

Models are trained directly in two and three dimensions, allowing
visualization of their native latent spaces without dimensionality
reduction.

The analysis includes:

- Comparison of grayscale and Colored MNIST representations.
- Interactive three-dimensional latent space visualization.
- Linear classification of digit identity and color.
- Local neighborhood purity.
- Cross-color generalization of digit classifiers.
- Digit preservation along latent interpolation paths.
- Comparison of Langevin sampling algorithms.

MCMC and Langevin Dynamics
--------------------------

Langevin dynamics is used to investigate the geometry, connectivity
and mixing properties of latent distributions.

Two target densities are considered in the extended experiments.

**Model prior**

For VAE and IWAE, the target is the standard multivariate Gaussian:

.. math::

   \pi(z) = p(z) = \mathcal{N}(z; 0, I).

For VAE with VampPrior, the target is a learned mixture of variational
posteriors conditioned on trainable pseudo-inputs:

.. math::

   \pi(z) = p_{\phi}(z)
   = \frac{1}{M} \sum_{m=1}^{M} q_{\phi}(z \mid u_m).

**Empirical aggregate posterior**

The second target describes the distribution of latent representations
of real observations:

.. math::

   \pi(z) = q_R(z)
   = \frac{1}{R} \sum_{i=1}^{R} q_{\phi}(z \mid x_i).

Both distributions admit independent sampling, providing a reference
for evaluating MCMC performance.

The following algorithms are investigated:

- Unadjusted Langevin Algorithm (ULA).
- Metropolis-Adjusted Langevin Algorithm (MALA).
- Preconditioned Metropolis-Adjusted Langevin Algorithm (PMALA).

Sampling performance is evaluated using acceptance rates, effective
sample size (ESS), rank-normalized split R-hat, sliced Wasserstein
distance and the evolution of decoded images along sampling trajectories.

Main Findings
-------------

- Color strongly influences latent space organization. Even in two
  dimensions, color clusters are well separated, while digit identity
  is primarily preserved within local neighborhoods.

- Increasing latent dimensionality from two to three substantially
  improves digit classification, cross-color generalization and
  interpolation quality.

- IWAE achieves the strongest cross-color generalization and digit
  preservation along recoloring paths in the 3D experiments.

- VampPrior produces visually promising independent samples while
  introducing a more challenging distribution for local MCMC methods.

- Langevin dynamics efficiently explores the standard Gaussian prior
  but experiences severe mixing difficulties when sampling from
  empirical aggregate posteriors.

- High acceptance rates and initialization from the target distribution
  do not guarantee efficient exploration of a multimodal distribution.

Implementation
--------------

The experiments are implemented in Python using Jupyter notebooks
and are designed to run in Google Colab with GPU acceleration.

Main libraries:

- PyTorch
- NumPy
- SciPy
- Pandas
- Scikit-learn
- Matplotlib
- Plotly
- tqdm

The notebooks include dataset preparation, model training,
visualization, numerical evaluation and MCMC experiments.

References
----------

1. Kingma, D. P., and Welling, M. (2014).
   `Auto-Encoding Variational Bayes <https://arxiv.org/abs/1312.6114>`_.

2. Burda, Y., Grosse, R., and Salakhutdinov, R. (2016).
   `Importance Weighted Autoencoders <https://arxiv.org/abs/1509.00519>`_.

3. Tomczak, J. M., and Welling, M. (2018).
   `VAE with a VampPrior <https://arxiv.org/abs/1705.07120>`_.

4. Roberts, G. O., and Tweedie, R. L. (1996).
   `Exponential Convergence of Langevin Distributions and Their
   Discrete Approximations <https://doi.org/10.2307/3318418>`_.

5. Vehtari, A., et al. (2021).
   `Rank-Normalization, Folding, and Localization: An Improved
   R-hat for Assessing Convergence of MCMC
   <https://arxiv.org/abs/1903.08008>`_.
