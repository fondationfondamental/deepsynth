# `deepsynth/diffusion/tab_ddpm/`: the diffusion core

**Origin.** Adapted from TabDDPM:

> Kotelnikov, Baranchuk, Rubachev, Babenko. *TabDDPM: Modelling Tabular Data with Diffusion Models*. ICML 2023.
> https://github.com/yandex-research/tab-ddpm. MIT License, see `LICENSE.md` at the root of this repository.

**Changed for DeepSynth.** Much of this code was rewritten for the method. That is why it lives here, next to the
diffusion code that uses it, and not in `deepsynth/external/`.

| File | Main changes for DeepSynth |
|---|---|
| `gaussian_multinomial_diffsuion.py` | `x0` parametrization (the network predicts the clean latent) next to `eps`; min-SNR loss weighting (`snr_gamma`); conditional training with a share of conditions hidden (`p_uncond`); sampling with classifier-free guidance (`sample_with_cond`, `sample_all_cond`, `cfg_scale`) |
| `modules.py` | `MLPDiffusionMultiCond`: the denoiser conditioned on several categorical columns at once |
| `utils.py`, `__init__.py` | as in TabDDPM |

The file name `gaussian_multinomial_diffsuion.py` (sic) is TabDDPM's, kept as is.
