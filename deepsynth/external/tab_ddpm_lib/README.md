# `deepsynth/external/tab_ddpm_lib/`: TabDDPM's helper library

**Origin.** The `lib/` package of TabDDPM:

> Kotelnikov, Baranchuk, Rubachev, Babenko. *TabDDPM: Modelling Tabular Data with Diffusion Models*. ICML 2023.
> https://github.com/yandex-research/tab-ddpm. MIT License, see `LICENSE.md` at the root of this repository.

It provides the dataset transforms and loaders that the diffusion training and sampling use. Its files refer to each
other through relative imports only. The diffusion code imports it as `import deepsynth.external.tab_ddpm_lib as lib`,
so the rest of that code still calls it `lib`.

**Changed for DeepSynth** (small changes only):

| File | Change |
|---|---|
| `data.py` | `OneHotEncoder(sparse=...)` renamed to `sparse_output=...` (newer scikit-learn); a few `[DEBUG]` prints around the normalization |
| `util.py` | `Timer` reimplemented with `time.time()` instead of subclassing `zero.Timer` |

**Import side effect, kept on purpose.** Importing this package calls `torch.set_num_threads(1)` and icecream's `install()`
(see `__init__.py`). Only the diffusion steps import it, so only they run single-threaded. Removing the call would change
how the diffusion steps compute, so it stays. See `docs/ARCHITECTURE.md`, "Known quirks kept on purpose".
