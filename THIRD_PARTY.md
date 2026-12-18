# Third-Party Licenses & Attributions

This file records every external digital twin, dataset, model weight, and library used by this project, along with its license and how it is integrated.

> **Hygiene rule:** Never vendor source code with restrictive or incompatible terms (such as Virtual SEM `CECILL-B` / all-rights-reserved headers) into this repository. Call hosted APIs or install packages as external dependencies and document them below.

| Component | Source / URL | License | Integration Mode | Required Citation / Attribution |
|---|---|---|---|---|
| **Challenge 1.27 Scoring Client (`scoring_client.py`)** | `https://github.com/KalininGroup/2026_ML_for_Microscopy` (`1.27_Trust the Fill`) | MIT License | Vendored client in `spikes/1.27-trust-the-fill/scoring_client.py` | Copyright (c) 2026 Kalinin Group at UT Knoxville; Aditya Raghavan (UTK) |
| **Challenge 1.27 Hidden-Truth Scoring Space** | `https://huggingface.co/spaces/adityaraghavan98/mic-hackathon-1.27-scoring` | External hosted API | Called remotely via `gradio_client` (`maps_per_group=0`); only verbatim metric JSONs saved | Aditya Raghavan, Kalinin Group, University of Tennessee, Knoxville |
| **Challenge 1.27 Masked Datasets (`afm_height`, `pfm_amplitude`, `topography`, `kpfm`, `stem`)** | Downloaded at runtime from `adityaraghavan98/mic-hackathon-1.27-scoring` (`/get_data`) | Unstated dataset license (not committed; untracked in `data/raw/`) | Downloaded on demand for `--live` runs only; never committed | `pycroscopy/DTMicroscope` (Kalinin Group, UTK); Richard (Yu) Liu & Aditya Raghavan (UTK); Boris Slautin (UTK); Newsha Javanmardi (UTK); Austin Houston (UTK, CAMM Hackathon #10) |
| **Internal Kalman-RTS & Biharmonic Lineage (Challenge 1.2 spike)** | Project-internal Challenge 1.2 spike branch (`kalman_rts.py`, `method.py`; separate branch, not on this branch) | Project MIT License | Adapted and upgraded (scale-invariant affine norm, intersection-safe 2D RTS, 2D Bragg detector) in `spikes/1.27-trust-the-fill/backbone.py` | Inspired by Reddy & Kalinin (`arXiv:2609.10638`) and Hÿtch et al. (1998) GPA lock-in demodulation |
| **NumPy / SciPy / scikit-image** | PyPI (`numpy`, `scipy`, `scikit-image`) | BSD-3-Clause | External Python dependencies (`requirements.txt`) | Harris et al. (2020); Virtanen et al. (2020); van der Walt et al. (2014) |
| **`gradio_client`** | PyPI (`gradio_client`) | Apache-2.0 | External Python dependency (`requirements.txt`) | Gradio / Hugging Face |
| **DRUNet grayscale weights `drunet_gray.pth` (Tier 2 only)** | `https://huggingface.co/deepinv/drunet`, file `drunet_gray.pth` at revision `7e079a6800958ae777b48e41fc1202a2ee21ecbe` (`7e079a68`); file SHA-256 `e27fb29456732c604c8ee3ac3e92ecadd2a7a4e36a8be675e92ebbf93a240de4`, 130,569,961 bytes | BSD-3-Clause (model card `license: bsd-3-clause`) | **Not committed.** Downloaded at runtime by `spikes/1.27-trust-the-fill/drunet_fwsp/drunet_model.py` to the local torch hub cache and rejected unless its SHA-256 matches; loaded frozen (`strict=True`), never fine-tuned | Copyright (c) 2023, deepinv (DeepInverse); notice below |
| **DRUNet architecture lineage: `cszn/DPIR` (Tier 2 only)** | `https://github.com/cszn/DPIR` | MIT License | Architecture re-implemented in pure PyTorch in `drunet_fwsp/drunet_model.py` so the checkpoint loads with `strict=True`; no DPIR source file is vendored | Copyright (c) 2020 Kai Zhang; Zhang et al., "Plug-and-Play Image Restoration with Deep Denoiser Prior", IEEE TPAMI 44(10), 6360-6376 |
| **PyTorch (Tier 2 only)** | PyPI (`torch`) | BSD-3-Clause (BSD-style) | External dependency of the optional Tier-2 stage only; Tier 1 and both replays do not need it | PyTorch contributors |

---

## Upstream MIT License Notice (`scoring_client.py`)

`spikes/1.27-trust-the-fill/scoring_client.py` is vendored verbatim from `KalininGroup/2026_ML_for_Microscopy` (`1.27_Trust the Fill/scoring_client.py`) under the MIT License:

```text
MIT License

Copyright (c) 2026 Kalinin Group at UT Knoxville

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Upstream BSD-3-Clause Notice (`deepinv/drunet`, Tier 2 weights and architecture)

The optional Tier-2 stage (`spikes/1.27-trust-the-fill/drunet_fwsp/`) loads `drunet_gray.pth` from `deepinv/drunet` (BSD-3-Clause, per the model card) and re-implements its DRUNet architecture. The DeepInverse license text (from `github.com/deepinv/deepinv`, `LICENSE`):

```text
BSD 3-Clause License

Copyright (c) 2023, deepinv

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```
