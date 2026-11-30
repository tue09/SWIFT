<p align="center">
  <a href="https://tue09.github.io/SWIFT.github.io/">
    <img src="assets/banner.png" alt="SWIFT: Token-Level Self-Play with Importance-Aware Guidance for Large Language Models (NeurIPS 2025)" width="100%">
  </a>
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=3VvdoCcVPU"><img src="https://img.shields.io/badge/Paper-OpenReview-0f766e?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Paper"></a>
  <a href="https://tue09.github.io/SWIFT.github.io/"><img src="https://img.shields.io/badge/Project-Page-0891b2?style=for-the-badge&logo=githubpages&logoColor=white" alt="Project page"></a>
  <a href="https://tue09.github.io/SWIFT.github.io/#video"><img src="https://img.shields.io/badge/Demo-Video-2563eb?style=for-the-badge&logo=youtube&logoColor=white" alt="Demo video"></a>
  <img src="https://img.shields.io/badge/NeurIPS-2025-0d9488?style=for-the-badge" alt="NeurIPS 2025">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-0f1e33?style=for-the-badge" alt="License: Apache 2.0"></a>
</p>

<p align="center">
  <b>Tue Le</b><sup>1</sup> · <b>Hoang Tran Vuong</b><sup>1</sup> · <b>Quyen Tran</b><sup>2</sup> · <b>Linh Ngo Van</b><sup>1</sup> · <b>Mehrtash Harandi</b><sup>3</sup> · <b>Trung Le</b><sup>3</sup><br>
  <sup>1</sup>Hanoi University of Science and Technology &nbsp; <sup>2</sup>Rutgers University &nbsp; <sup>3</sup>Monash University
</p>

<p align="center">
  <a href="#-demo">Demo</a> ·
  <a href="#-why-swift">Why SWIFT</a> ·
  <a href="#-method">Method</a> ·
  <a href="#-different-tokenizers-no-problem">Tokenizers</a> ·
  <a href="#-results">Results</a> ·
  <a href="#-getting-started">Getting started</a> ·
  <a href="#-citation">Citation</a>
</p>

> [!TIP]
> **TL;DR.** Self-play fine-tuning (SPIN) pushes every token of an answer equally hard. **SWIFT** (**S**elf-Play **W**e**i**ghted **F**ine-**T**uning) asks a stronger *teacher* model which tokens actually matter and reweights the self-play objective token by token. It works even when teacher and student use **different tokenizers**, needs **no preference labels**, and doubles as a **knowledge-distillation** method.

---

## 🎬 Demo

<p align="center">
  <a href="https://tue09.github.io/SWIFT.github.io/#video">
    <img src="assets/swift_demo.gif" alt="Animated walkthrough of SWIFT: teacher-guided token importance and how token weights are aligned across different tokenizers" width="100%">
  </a>
  <br>
  <sub>A stronger teacher scores every token, and SWIFT carries those weights across different tokenizers. <a href="https://tue09.github.io/SWIFT.github.io/#video"><b>Watch the full 95-second video (with sound) →</b></a></sub>
</p>

## 💡 Why SWIFT?

Large language models often give responses that drift from what a person would actually write or want. A widely used fix is to train them to prefer human-written answers over their own, as in [SPIN](https://arxiv.org/abs/2401.01335). But human-written answers are not always an ideal learning target: they can contain imperfections, and even high-quality answers can be phrased in different yet equally valid ways. And as the model improves, its own "rejected" answers start to contain good tokens too.

So **should every token receive equal importance during training?** SWIFT says no. A stronger teacher estimates the importance of each token, and the student focuses on the tokens that matter most. The teacher never generates text and is never matched logit by logit; it only tells the student where to look.

<p align="center"><i>&ldquo;The more capable a model becomes, the more precise its guidance needs to be.&rdquo;</i></p>

## 🧭 Method

<p align="center">
  <img src="assets/overview.png" alt="SWIFT overview: (1) self-play data with a human-written chosen answer y and the student's own rejected answer y'; (2) teacher-guided token importance weights; (3) weighted self-play update, repeated for 4 iterations" width="100%">
</p>

Each SWIFT iteration has three steps:

| Step | What happens | Script |
|:--:|---|---|
| **1 · Generate** | The current student $\pi_{\theta_k}$ answers the SFT prompts, producing its own answers $y'$. | `generate_vllm.py` |
| **2 · Weigh** | The teacher and the student score every token of $y$ and $y'$ in one offline forward pass, giving importance weights $\omega_t$. | `token_weight_estimation.py` |
| **3 · Train** | The student minimizes the token-weighted self-play objective; the result $\pi_{\theta_{k+1}}$ starts the next iteration. | `train.py` |

**Teacher-guided token importance.** A token gets a large weight when the teacher finds it much more likely than the student does:

```math
\omega_t^{\text{raw}} = k\cdot\exp\Big(\mu\cdot\mathrm{clamp}\Big(\log\frac{\pi_{\theta^T}(y_t\mid x,y_{\lt t})}{\pi_{\theta^S}(y_t\mid x,y_{\lt t})},\,L,\,U\Big)\Big),\qquad k=\mu=1,\; L=-0.5,\; U=1.5
```

**Weighted self-play objective.** Starting from token-level distribution matching, SWIFT arrives at an advantage-based objective in which the per-token log-ratios of the chosen answer $y$ and the self-generated answer $y'$ are reweighted by $\omega$ (paper, Eq. 13):

```math
\min_{\pi_{\theta^S}}\;\mathbb{E}_{(x,y)\sim D,\;y'\sim\pi_{\theta^S_k}(\cdot\mid x)}\Big[\ell\big(u(x,y,y',\pi_{\theta^S},\omega)-v(x,y,y',\pi_{\theta^S},\omega)\big)\Big],\qquad \ell(t)=\log\big(1+e^{-t}\big)
```

where $u$ is the token-weighted log-ratio margin between $y$ and $y'$, and $v$ is a weighted sequence-level KL term. With all $\omega_t = 1$, every token counts the same, as in SPIN.

## 🔤 Different tokenizers? No problem

Teacher and student rarely share a tokenizer: the teacher may read "Taylor" as one token while the student reads it as `Tay` + `lor`. SWIFT aligns both tokenizations on **shared components**, i.e. every full word together with its leading whitespace, which BPE, SentencePiece and WordPiece all respect.

<p align="center">
  <img src="assets/tokenizer_mapping.png" alt="Tokenizer alignment example for 'Taylor Swift is a singer not an AI algorithm': teacher tokens (red) and student tokens (blue) both map to shared word components (green); each student token averages D(a - b) over the teacher tokens in its component" width="100%">
</p>

Each student token $y_i^S$ in component $c_h$ averages over the teacher tokens $T(c_h)$ in the same component:

```math
\omega_i^S=\frac{1}{|T(c_h)|}\sum_{y_r^T\in T(c_h)} k\cdot\exp\Big(\mu\cdot\mathrm{clamp}\Big(\log\frac{\pi_{\theta^T}(y_r^T\mid x,y^T_{\lt r})}{\pi_{\theta^S}(y_i^S\mid x,y^S_{\lt i})},\,L,\,U\Big)\Big)
```

This covers all three cases: one teacher token split into several student tokens (`Taylor` → `Tay`, `lor`), one-to-one tokens (`ĠSwift`), and several teacher tokens merged into one student token (`Ġalgo`, `rithm` → `Ġalgorithm`). With a shared tokenizer the weights simply carry over, $\omega_t = \omega_t^{\text{raw}}$. Segmentation is $O(n)$ in the number of characters, and each model needs a single forward pass per response. Try it interactively on the [project page](https://tue09.github.io/SWIFT.github.io/#tokenizers).

## 📊 Results

All figures and tables below are taken directly from the paper.

### Alignment: Qwen1.5-1.8B student, Zephyr-7B-SFT teacher

| Method | ARC | TruthfulQA | Winogrande | GSM8k | MMLU | HellaSwag | **Avg** |
|---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| *Teacher (Zephyr-7B)* | *60.41* | *43.73* | *74.19* | *26.76* | *60.92* | *82.85* | *58.14* |
| SFT\* | 39.08 | 38.42 | 58.64 | 19.03 | 41.30 | 60.09 | 42.76 |
| DPO† | 39.33 | 38.37 | 59.12 | 19.18 | 41.30 | **61.74** | 43.17 |
| IPO† | 37.29 | 38.09 | 61.04 | 32.52 | 44.40 | 60.62 | 45.66 |
| TDPO† | 39.08 | 38.12 | 58.47 | 20.70 | 41.29 | 61.22 | 43.15 |
| TIS-DPO† | **40.44** | 39.09 | 61.27 | 30.71 | 41.61 | 61.66 | 45.80 |
| SPIN\* | 39.93 | **40.46** | 58.17 | 18.42 | 40.81 | 61.42 | 43.20 |
| 🔥 **SWIFT\*** | 39.78 | 39.12 | **61.48** | **37.93** | **44.84** | 61.63 | **47.46** |

<sub>Paper Table 1. HuggingFace Open LLM Leaderboard tasks. \* trained on Ultrachat200k SFT data only. † trained on UltraFeedback Binarized (62k GPT-4-labeled preference pairs). **Bold** = best student per column.</sub>

<p align="center">
  <img src="assets/paper_fig1a_mtbench.png" alt="Paper Figure 1a: MT-Bench pairwise comparison judged by GPT-4. SWIFT wins 44.4% vs SFT, 41.9% vs DPO and 44.4% vs SPIN" width="49%">
  <img src="assets/paper_fig1b_reward.png" alt="Paper Figure 1b: during iteration 0, SWIFT's chosen reward rises and its rejected reward falls, while both SPIN rewards decline" width="49%">
  <br>
  <sub><b>Paper Figure 1.</b> Left: MT-Bench pairwise comparison with GPT-4 as the judge. Right: chosen and rejected rewards during iteration 0.</sub>
</p>

<p align="center">
  <img src="assets/paper_fig2_iterations.png" alt="Paper Figure 2: SPIN vs SWIFT from SFT through iteration 3 on MMLU, HellaSwag and the average; SWIFT stays above SPIN at every iteration" width="90%">
  <br>
  <sub><b>Paper Figure 2.</b> SPIN vs. SWIFT across self-play iterations, starting from the same SFT model.</sub>
</p>

<table>
<tr>
<td valign="top" width="44%">

**Ablation: token-weight estimation** (paper Table 3)

| Methods | iter 0 | iter 1 | iter 2 | iter 3 |
|---|:--:|:--:|:--:|:--:|
| rand weight | 40.37 | 39.71 | 38.85 | 34.95 |
| equal weight | 42.74 | 43.05 | 43.11 | 43.23 |
| contrastive weight | 44.75 | 45.03 | 45.11 | 45.27 |
| reverse weight | 33.21 | 31.05 | 27.88 | 25.43 |
| 🔥 **SWIFT** | **46.94** | **47.12** | **47.02** | **47.46** |

</td>
<td valign="top" width="56%">

**Time cost: SWIFT vs. TIS-DPO (D)** (paper Table 6)

<table>
<tr><th rowspan="2">Iter</th><th colspan="3">SWIFT</th><th colspan="3">TIS-DPO (D)</th></tr>
<tr><th>Gen.</th><th>Weights</th><th>Train</th><th>Gen.</th><th>Weights</th><th>Train</th></tr>
<tr><td align="center">0</td><td>0.52h</td><td><b>3.08h</b></td><td>6.03h</td><td>0.52h</td><td>15.33h</td><td>6.16h</td></tr>
<tr><td align="center">1</td><td>0.51h</td><td><b>3.05h</b></td><td>6.13h</td><td>0.52h</td><td>15.24h</td><td>6.10h</td></tr>
<tr><td align="center">2</td><td>0.52h</td><td><b>3.10h</b></td><td>6.01h</td><td>0.50h</td><td>15.15h</td><td>6.08h</td></tr>
<tr><td align="center">3</td><td>0.49h</td><td><b>3.05h</b></td><td>6.10h</td><td>0.51h</td><td>15.28h</td><td>6.06h</td></tr>
</table>

</td>
</tr>
</table>

### Knowledge distillation: Qwen2.5-7B-Instruct → GPT2-1.5B (ROUGE-L)

SWIFT uses the teacher for *reward-guided token weighting* rather than logit or hidden-state matching. Weights are computed once offline, so the teacher does not have to stay in memory during training.

| Methods | Dolly | Alpaca | S-NI | Dialogue Sum | **Avg** |
|---|:--:|:--:|:--:|:--:|:--:|
| *Teacher* | *28.49 ± 0.21* | *35.75 ± 0.25* | *32.35 ± 0.24* | *35.24 ± 0.08* | *32.96* |
| SFT | 21.83 ± 0.28 | 27.15 ± 0.31 | 23.16 ± 0.15 | 30.74 ± 0.17 | 25.72 |
| ULD | 24.52 ± 0.28 | 29.17 ± 0.22 | 24.18 ± 0.08 | 32.74 ± 0.35 | 27.65 |
| MinED | 25.52 ± 0.44 | 30.41 ± 0.56 | 25.09 ± 0.25 | **33.83 ± 0.24** | 28.71 |
| DSKD | 25.38 ± 0.46 | 30.48 ± 0.38 | 25.92 ± 0.18 | 33.82 ± 0.23 | 28.90 |
| 🔥 **SWIFT** | **25.94 ± 0.32** | **30.69 ± 0.33** | **26.43 ± 0.19** | 33.74 ± 0.13 | **29.20** |

<sub>Paper Table 2.</sub>

<details>
<summary><b>More results: larger backbones, reasoning &amp; agentic tasks, teacher quality</b></summary>
<br>

**Larger backbones** (teacher Qwen3-32B, Open LLM Leaderboard average; paper Table 12)

| Student | Base | DPO | SPIN | SWIFT |
|---|:--:|:--:|:--:|:--:|
| Mistral-7B-v0.1 | 59.34 | 59.55 | 60.17 | **63.50** |
| Qwen2.5-7B-Instruct | 71.55 | 71.00 | 71.92 | **73.08** |

**Reasoning and agentic tasks** (student Qwen2.5-7B-Instruct, teacher Qwen3-32B; paper Tables 10–11)

| Benchmark | Base | DPO | SPIN | SWIFT |
|---|:--:|:--:|:--:|:--:|
| BBH | 65.07 | 64.23 | 64.85 | **66.01** |
| DROP | 59.28 | 59.10 | 58.62 | **62.03** |
| ToolBench Act.EM ↑ | 46.69 | 46.12 | 47.01 | **48.36** |
| ToolBench F1 ↑ | 40.51 | 40.63 | 40.73 | **42.08** |
| ToolBench HalluRate ↓ | 1.60 | 1.44 | 1.42 | **1.40** |

**Teacher quality** (student Qwen1.5-1.8B; paper Table 13): stronger teachers help slightly, but SWIFT does not depend on a very capable teacher.

| Teacher | Teacher avg | Student avg |
|---|:--:|:--:|
| Zephyr-7B-SFT-Full | 58.14 | 47.46 |
| Qwen2.5-7B-Instruct | 71.54 | 47.82 |
| Qwen3-32B | 75.63 | **48.07** |

</details>

## 🚀 Getting started

### 1. Installation

```bash
git clone https://github.com/tue09/SWIFT.git && cd SWIFT
conda env create -f environment.yml -n SWIFT
conda activate SWIFT
pip install -r requirements.txt
```

### 2. Data

| Data | Source | Used for |
|---|---|---|
| SFT data | [UCLA-AGI/SPIN_iter1](https://huggingface.co/datasets/UCLA-AGI/SPIN_iter1) | SWIFT and SPIN (prompts + human-written answers) |
| Preference data | [HuggingFaceH4/ultrafeedback_binarized](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized) | DPO-family baselines only |

The scripts expect the following layout (generated responses and token weights are written into the iteration folders automatically):

```text
data/
└── Ultrachat200k/
    ├── SFT/
    │   └── trainSFT.jsonl      # prompts + human-written answers
    ├── DPO/                    # preference data for the baselines
    ├── SPIN/ite0 … ite3/       # SPIN self-play data per iteration
    └── WSPIN/ite0 … ite3/      # SWIFT self-play data + token weights per iteration
```

> [!NOTE]
> `WSPIN` (*Weighted SPIN*) is SWIFT's working name inside the code: folders, checkpoints and some script names use it.

### 3. Models

```bash
python scripts/download.py   # downloads the teacher (alignment-handbook/zephyr-7b-sft-full) into model_hub/
```

Place the SFT student checkpoint at `model_hub/Qwen1.5-1.8B/SFT`. Iteration checkpoints are saved to `model_hub/Qwen1.5-1.8B/WSPIN/ite{0..3}`.

### 4. Train

```bash
bash scripts/_SWIFT_full.sh   # SWIFT: 4 × (generate → token weights → weighted training)
bash scripts/_SPIN_full.sh    # SPIN baseline
```

<details>
<summary><b>Run the pipeline step by step</b></summary>
<br>

| Iteration | Generate $y'$ | Token weights $\omega$ | Train |
|:--:|---|---|---|
| 0 | `scripts/ite0_generate.sh` | `scripts/ite0_weight_estimation.sh` | `scripts/ite0_full.sh` *(all three steps)* |
| 1 | `scripts/ite1_generate_WSPIN.sh` | `scripts/ite1_weight_estimation.sh` | `scripts/ite1_full_WSPIN.sh` |
| 2 | `scripts/ite2_generate_WSPIN.sh` | `scripts/ite2_weight_estimation.sh` | `scripts/ite2_full_WSPIN.sh` |
| 3 | `scripts/ite3_generate_WSPIN.sh` | `scripts/ite3_weight_estimation.sh` | `scripts/ite3_full_WSPIN.sh` |

Token weights are computed by `token_weight_estimation.py` with `--model_name_1` (teacher) and `--model_name_2` (current student). Training uses `train.py` with `loss=tisdpo` on the weighted data; the SPIN baseline uses `loss=dpo` on unweighted data (`scripts/ite*_full_SPIN.sh`).

</details>

## 📁 Repository structure

```text
SWIFT/
├── train.py                     # training entry point (Hydra config in config/)
├── trainers.py                  # weighted self-play / DPO-family losses
├── token_weight_estimation.py   # teacher-guided token weights + cross-tokenizer alignment
├── generate_vllm.py, generate.py# sample the student's own answers y′
├── preference_datasets.py       # data loading for (x, y, y′, ω)
├── config/                      # config.yaml, loss/, model/, transform/
├── scripts/                     # end-to-end and per-iteration pipelines
└── model_hub/                   # checkpoints (teacher, SFT student, iterations)
```

## 📝 Citation

If SWIFT is useful for your research, please cite:

```bibtex
@inproceedings{le2025swift,
  title     = {Token-Level Self-Play with Importance-Aware Guidance for Large Language Models},
  author    = {Le, Tue and Vuong, Hoang Tran and Tran, Quyen and Van, Linh Ngo and Harandi, Mehrtash and Le, Trung},
  booktitle = {The Thirty-ninth Annual Conference on Neural Information Processing Systems},
  year      = {2025},
  url       = {https://openreview.net/forum?id=3VvdoCcVPU}
}
```

## 🙏 Acknowledgements

SWIFT builds on the ideas of [SPIN](https://arxiv.org/abs/2401.01335), [DPO](https://arxiv.org/abs/2305.18290) and [TIS-DPO](https://arxiv.org/abs/2410.04350). Trung Le and Mehrtash Harandi were supported by the ARC Discovery Project grants DP230101176 and DP250100262, and by the Air Force Office of Scientific Research under award number FA9550-23-S-0001.

## 📄 License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE).

<p align="center"><a href="https://tue09.github.io/SWIFT.github.io/"><img src="https://img.shields.io/badge/Visit_the_project_page-tue09.github.io%2FSWIFT.github.io-0891b2?style=flat-square" alt="Visit the project page"></a></p>
