<div align="center">

# UNCODE: Empirical Analysis of Decoding Biases in Masked Diffusion Models

<p>
  <a href="https://passionate11.github.io/">Pengcheng Huang</a>, Tianming Liu, <a href="http://faculty.neu.edu.cn/liuzhenghao/zh_CN/index.htm">Zhenghao Liu</a>, Yukun Yan, Shuo Wang, <a href="http://team.neu.edu.cn/NEUNLPLab/zh_CN/article/411756/content/2225.htm">Tong Xiao</a>, Zulong Chen, Maosong Sun
</p>

<p>
  <a href="https://github.com/NEUIR/Uncode">
    <img src="https://img.shields.io/badge/GitHub-UNCODE-black?logo=github"/>
  </a>
  <a href="https://arxiv.org/abs/2508.13021">
    <img src="https://img.shields.io/badge/Paper-arXiv:2508.13021-B31B1B?logo=arxiv&logoColor=white"/>
  </a>
  <a href="https://passionate11.github.io/Uncode-project-page/">
    <img src="https://img.shields.io/badge/Project-Page-4f46e5?logo=githubpages&logoColor=white"/>
  </a>
  <a href="https://huggingface.co/papers/2508.13021">
    <img src="https://img.shields.io/badge/Daily%20Papers-UNCODE-yellow?logo=huggingface&logoColor=white"/>
  </a>
  <a href="https://aclanthology.org/2026.acl-long.311/">
    <img src="https://img.shields.io/badge/ACL%202026-Oral-ed1c24"/>
  </a>
  <a href="https://huggingface.co/spaces/chengpingan/unmasking-order-in-diffusion-language-models">
    <img src="https://img.shields.io/badge/HF%20Space-Unmasking%20Order-0d9488?logo=huggingface&logoColor=white"/>
  </a>
  <a href="https://huggingface.co/datasets/chengpingan/masked-diffusion-decoder-results">
    <img src="https://img.shields.io/badge/Data-Table%201%20CSV-ff9d00?logo=huggingface&logoColor=white"/>
  </a>
  <a href="https://doi.org/10.5281/zenodo.25407571">
    <img src="https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.25407571-1682d4?logo=zenodo&logoColor=white"/>
  </a>
  <a href="https://modelscope.cn/datasets/pingan1112321/masked-diffusion-decoder-results">
    <img src="https://img.shields.io/badge/ModelScope-Table%201%20CSV-624aff"/>
  </a>
  <a href="https://colab.research.google.com/github/NEUIR/Uncode/blob/master/notebooks/uncode_quickstart.ipynb">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"/>
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-green.svg"/>
  </a>
</p>

<p>
  <b>A training-free decoding-calibration framework that fixes two systematic biases<br/>
  in Masked Diffusion Models — improving reasoning &amp; planning by 7%+ across 3 MDMs and 7 benchmarks.</b>
</p>


</div>

<p align="center">
  <a href="#quickstart">⚡ 30s Quickstart</a> •
  <a href="#introduction">📖 Introduction</a> •
  <a href="#news">🎉 News</a> •
  <a href="#setup">⚙️ Setup</a> •
  <a href="#evaluation">📃 Evaluation</a> •
  <a href="#trajectory">📈 Trajectory</a> •
  <a href="#algorithm">💻 Algorithm</a> •
  <a href="#citation">📌 Citation</a> •
  <a href="#contact">📧 Contact</a>
</p>

---

<details>
<summary>🇨🇳 中文速览（掩码扩散语言模型解掩码顺序与解码偏差免训练校准）</summary>

- **论文与正式出处**：**ACL 2026 Main Oral**（*Empirical Analysis of Decoding Biases in Masked Diffusion Models*，[ACL Anthology](https://aclanthology.org/2026.acl-long.311/)，DOI `10.18653/v1/2026.acl-long.311`，[arXiv:2508.13021](https://arxiv.org/abs/2508.13021)；早期 v1/v2 曾用名 **PC-Sampler**）。
- **核心发现（两类解码偏差与任务依赖性）**：掩码扩散语言模型（LLaDA、Dream 等）的不确定性采样存在**刚性边界偏差**（首尾位置被提前揭开，坍缩为 U 形轨迹）与**平凡词偏差**（过度优先标点、空格等高频低信息量 token）。固定步数预算下，Confidence 采样在 GSM8K 上落后于 Semi-AR（`59.1%` vs. `77.9%`，论文 Figure 2），但在 4×4 数独上反而领先，表明解掩码顺序需匹配任务结构。
- **方法与量化结果**：**UNCODE** 通过位置感知轨迹加权与参考语料词频校准置信度进行免训练校准（不改模型权重与架构），在 3 个 MDM 底座（含 LLaDA、Dream）× 7 项推理/规划基准上平均提升 **>7%**（如 LLaDA-8B-Instruct 均分 `33.6 → 42.7`、MATH-500 `20.8% → 34.8%`；LLaDA-1.5-8B GSM8K 达 `82.2%`）。
- **与并行加速采样器的关系**：可免训练即插即用叠加至 `τ-leaping`、`EB-Sampler`、`Fast-dLLM` 等并行采样器，在保留原有 **2–4×** 加速比的同时额外带来 **>3%–7%** 精度增益（详见论文表 2 与附录 A.8）。
- **直达入口**：[项目主页](https://passionate11.github.io/Uncode-project-page/) · [Unmasking Order 主题导读](https://passionate11.github.io/unmasking-order/) · [交互式 HF Space](https://huggingface.co/spaces/chengpingan/unmasking-order-in-diffusion-language-models) · [Table 1 结果 CSV](https://huggingface.co/datasets/chengpingan/masked-diffusion-decoder-results) · [Zenodo DOI](https://doi.org/10.5281/zenodo.25407571) · [ModelScope 镜像](https://modelscope.cn/datasets/pingan1112321/masked-diffusion-decoder-results)

</details>

<a id="quickstart"></a>
<a id="cpu-quickstart"></a>
## ⚡ 30-Second Quickstart (Zero GPU)

Verify UNCODE's calibration formula, bundled LLaDA &amp; Dream reference corpora, and decoding debiasing **in under 1 second on CPU — with zero GPU and zero model downloads**:

### Option 1 — One-Click Colab (Zero Local Setup)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/NEUIR/Uncode/blob/master/notebooks/uncode_quickstart.ipynb)

Launch [`notebooks/uncode_quickstart.ipynb`](notebooks/uncode_quickstart.ipynb) directly on Free CPU Colab for interactive calibration plots, decoding bias diagnostics, and trajectory heatmaps (plus an optional 1-example LLaDA-8B-Instruct GPU smoke check).

### Option 2 — 3-Line Local CPU Demo (`< 1s`, 0 GPU)

```bash
git clone https://github.com/NEUIR/Uncode.git && cd Uncode
pip install -e .
uncode-demo --corpus llada --gen-length 16 --steps 16   # or: python examples/cpu_demo.py
```

Switch `--corpus dream` to inspect the bundled Dream-7B reference prior, or pass `--save-plot /tmp/uncode_demo.png` to export a 4-panel trajectory heatmap.

### Option 3 — Full Paper Benchmark (GPU, LLaDA &amp; Dream)

```bash
pip install -r requirements.txt && pip install --no-deps -e .
DEVICE=cuda:0 bash scripts/eval_pc_sampler.sh
```

### Quickstart Matrix

| Goal | Hardware | Time | Command |
| :--- | :--- | :--- | :--- |
| **Zero-GPU Debiasing Demo** (LLaDA &amp; Dream priors) | CPU only | `< 1s` | `uncode-demo --corpus llada --gen-length 16 --steps 16` |
| **Unit &amp; Regression Tests** (all 8 decoding modes) | CPU only | `~5s` | `pip install -e ".[dev]" && pytest -q` |
| **Full 7-Benchmark Paper Eval** (LLaDA-8B / Dream-7B) | 1× CUDA GPU | Full run | `DEVICE=cuda:0 bash scripts/eval_pc_sampler.sh` |

- **Programmatic API:** `from uncode import pc_sampler_function, load_baseline_prior, generate_with_pc_sampler` exposes the core calibration and generation routines directly.
- **Portable shell runners:** All scripts in `scripts/eval_*.sh` run from either the repository root or `scripts/` and accept `DEVICE`, `MODEL_NAME`, `BASELINE_PATH`, and `RESULTS_DIR` environment overrides.

---

<a id="introduction"></a>
## 📖 Introduction

**UNCODE** (**UN**masking **C**alibration for Dec**O**ding **DE**biasing) is a *training-free* decoding-calibration method for masked diffusion language models (MDMs) such as LLaDA and Dream: it fixes the rigid boundary bias and trivial token bias of uncertainty-based samplers and improves reasoning and planning by **7%+ across 3 MDMs and 7 benchmarks** (e.g., LLaDA-8B-Instruct average 33.6 → 42.7), by unifying **global trajectory planning** with **content-aware informativeness maximization**.

> **Also known as PC-Sampler.** UNCODE was previously released as **PC-Sampler** ("PC-Sampler: Position-Aware Calibration of Decoding Bias in Masked Diffusion Models", [arXiv 2508.13021 v1](https://arxiv.org/abs/2508.13021v1)). The ACL 2026 version is the same line of work under its final name; please cite the ACL 2026 version below.

Uncertainty-based samplers, when applied to MDMs, suffer from two systematic decoding biases:

- **🔴 Rigid Boundary Bias** — boundary tokens (BOS/EOS, sentence edges) are decoded first, collapsing decoding into a fixed *U-shaped* trajectory and committing to an answer before the reasoning is built.
- **🟡 Trivial Token Bias** — high-frequency, low-information tokens (punctuation, spaces, fillers) get over-prioritized, spending the decoding budget on surface structure instead of reasoning content.

UNCODE fixes both with a **position-aware weighting mechanism** and a **calibrated, frequency-aware confidence score**, guiding the decoding path and suppressing premature selection of unimportant tokens — with **no fine-tuning and no architecture change**.

For related work on position selection, parallel commitment, and lookahead, see the [Unmasking Order reading guide](https://passionate11.github.io/unmasking-order/).

**Use it as a baseline.** For studies of unmasking order or reasoning in masked diffusion language models, compare UNCODE with confidence-based decoding while holding the checkpoint, prompt and decoding budget fixed. Start with the [MATH-500 comparison](#compare-uncode-with-confidence-decoding-on-math-500). For comparisons with efficient samplers, see Table 2 of the [ACL paper](https://aclanthology.org/2026.acl-long.311.pdf) for both task accuracy and speed.

<div align="center">
  <a href="https://passionate11.github.io/Uncode-project-page/">
    <img src="figs/teaser.png" width="640" alt="UNCODE teaser: rigid boundary bias, trivial token bias, and the ideal decoding trajectory."/>
  </a>
</div>

> 📄 Paper: [arXiv:2508.13021](https://arxiv.org/abs/2508.13021) · 🌐 Project page: **[passionate11.github.io/Uncode-project-page](https://passionate11.github.io/Uncode-project-page/)**

<a id="news"></a>
## 🎉 News

- **2026-04-07**: Our paper has been **accepted to ACL 2026 (Main Conference)**! 🎉
- **2025-09-12**: Release adds enhanced LLaDA decoding support, integrating recent semi- and non-autoregressive sampling strategies: [ReMDM](https://arxiv.org/pdf/2503.00307), [Fast-dLLM](https://arxiv.org/pdf/2505.22618v1), [Semi-AR](https://arxiv.org/abs/2502.09992), Margin-, Entropy- and Confidence-based samplers.
- **2025-08-19**: Released our [paper on arXiv](https://arxiv.org/abs/2508.13021) and [code on GitHub](https://github.com/NEUIR/Uncode).

## ✨ Highlights

| | |
|---|---|
| 🚀 **>7%** average gain over the strongest decoding baseline | 🧩 **3 × 7** MDM backbones × reasoning &amp; planning benchmarks |
| ⚖️ **44.7 ≈ 45.3** — LLaDA-1.5 + UNCODE rivals autoregressive Qwen-2.5-7B | 🔌 **0** extra training — plug-and-play, decoding-side only |

<a id="setup"></a>
## ⚙️ Setup

```bash
git clone https://github.com/NEUIR/Uncode.git
cd Uncode
conda create --name uncode python==3.10
conda activate uncode
pip install -r requirements.txt
pip install --no-deps -e .
```

<a id="evaluation"></a>
## 📃 Evaluation

UNCODE and all baseline methods can be evaluated across mathematical reasoning, code generation, and question-answering datasets: **HumanEval**, **MBPP**, **GSM8K**, **MATH-500**, **GPQA**, **Countdown**, and **Sudoku**. Results are saved to the `results/` folder.

### Compare UNCODE with confidence decoding on MATH-500

After [setup](#setup), run both conditions on a CUDA GPU with enough memory for LLaDA-8B-Instruct. Both use the bundled MATH-500 split, the same four-shot prompt, and 1,024 generation tokens and denoising steps. `original` selects confidence-based decoding. `pc_sampler` is the CLI name for UNCODE.

```bash
(
    set -e
    cd scripts
    result_dir=$(mktemp -d)
    data_path=../data/math500.jsonl
    for mode in original pc_sampler; do
        python eval.py \
            --task math500 \
            --model_name GSAI-ML/LLaDA-8B-Instruct \
            --device cuda:0 \
            --gen_length 1024 --steps 1024 --block_length 1024 \
            --temperature 0 \
            --mode "$mode" --lambd 0.25 --alpha 10 \
            --baseline_name ../data/baseline/reference_corpus.json \
            --data_path "$data_path" \
            --result_path "$result_dir/math500_$mode.txt"
    done
    awk '/^Total Accuracy:/ {print FILENAME, $NF}' "$result_dir"/math500_*.txt
)
```

To check the setup on one example, add `head -n 1 "$data_path" > "$result_dir/one-example.jsonl"` and `data_path="$result_dir/one-example.jsonl"` before the loop. Use the full split when reporting an accuracy comparison.

The script reports accuracy as a fraction. [Table 1 of the paper](https://aclanthology.org/2026.acl-long.311.pdf#page=7) reports **20.8%** for confidence decoding and **34.8%** for UNCODE on this checkpoint. Use these as published reference values. For your own comparisons, report the checkpoint and revision, prompt, generation length, denoising steps, block length, and UNCODE's `--lambd` and `--alpha`.

### Example — HumanEval with UNCODE

Change `--task` and `--mode` to evaluate on other datasets / decoding methods.

```bash
cd scripts
python eval.py \
    --task 'humaneval' \
    --model_name 'GSAI-ML/LLaDA-8B-Instruct' \
    --device 'cuda:0' \
    --gen_length 256 \
    --steps 256 \
    --block_length 256 \
    --mode pc_sampler \
    --lambd 0.25 \
    --alpha 10 \
    --data_path ../data/humaneval.jsonl \
    --result_path results/humaneval_pc_sampler
```

### Baseline decoding methods

| Decoding Method | Command | Decoding Method | Command |
|---|---|---|---|
| Semi-Autoregressive | `bash eval_semi_ar.sh` | Entropy | `bash eval_entropy.sh` |
| EB-Sampler | `bash eval_eb_sampler.sh` | Fast-dLLM | `bash eval_fast_dllm.sh` |
| Margin | `bash eval_margin.sh` | PC-Sampler | `bash eval_pc_sampler.sh` |
| ReMDM | `bash eval_remdm.sh` | Linear-Position | `bash eval_linear_position.sh` |

> All scripts live in `scripts/` and can be run from either the repository root (e.g. `bash scripts/eval_pc_sampler.sh`) or inside `scripts/` (`cd scripts`).

### Evaluation tools & consistency

- **GSM8K** and **GPQA** are evaluated with [`lm-eval`](https://github.com/EleutherAI/lm-evaluation-harness); the remaining datasets use `scripts/eval.py`.
- All methods share the **same evaluation scripts** to ensure consistent, comparable assessment.

### Painting heatmaps

Generate decoding-trajectory heatmaps for different methods:

```bash
cd scripts
bash heatmap.sh
```

Heatmap outputs are saved to the `heatmap_results/` folder.

<a id="trajectory"></a>
## 📈 Decoding Trajectory

The decoding strategy strongly shapes the **generation order** of MDMs. Existing uncertainty-based methods exhibit a **U-shaped** trajectory (the *rigid boundary bias*): boundary tokens (BOS/EOS) are unmasked early because the attention mechanism's local positional bias inflates their confidence, after which decoding converges inward.

UNCODE instead introduces **explicit trajectory control** via position-aware weighting, yielding an adaptive generation order tailored to each task. Trajectories on GSM8K for four representative samplers:

<div align="center">

| Confidence-based | Entropy-based | Margin-based | **UNCODE** |
|:---:|:---:|:---:|:---:|
| ![](figs/confidence.png) | ![](figs/entropy.png) | ![](figs/margin.png) | ![](figs/linear.png) |

</div>

### 🔑 Key Observations

- **Rigid Boundary Bias** — confidence/entropy/margin samplers consistently show the U-shaped pattern, decoding both sequence boundaries first. This limits their ability to capture the global dependencies needed for complex reasoning.
- **Trivial Token Bias** — uncertainty-based samplers over-prioritize semantically trivial, high-frequency tokens (newlines, spaces, `the`, `.`, `!`), leading to suboptimal reasoning paths.
- **Debiasing with UNCODE** — exponential positional weighting removes the U-shape, producing a natural progression aligned with the logical flow of reasoning.

On LLaDA-1.5-8B, UNCODE reaches **82.2% GSM8K accuracy** in [Table 1 of the paper](https://aclanthology.org/2026.acl-long.311.pdf#page=7).

<a id="algorithm"></a>
## 💻 Algorithm

UNCODE addresses the limitations of uncertainty-based sampling through two core components:

1. **Position-Aware Weighting** — an exponential decay over position regulates the decoding path, giving flexible control over generation order to match task structure.
2. **Calibrated Confidence Score** — a frequency-based adjustment from a reference corpus suppresses premature selection of trivial tokens, promoting semantically rich content.

Across seven benchmarks, UNCODE consistently outperforms existing MDM decoding strategies, narrowing the gap to state-of-the-art autoregressive models.

### Where to integrate it

At each denoising step, UNCODE reweights the scores used to rank masked positions before the sampler selects which tokens to reveal. For the method, see [Section 4.2, equations 5–7](https://aclanthology.org/2026.acl-long.311.pdf#page=5). The released LLaDA code uses `generate_with_pc_sampler` in [`src/generate.py`](src/generate.py), with `pc_sampler_function` providing the scoring step. When adapting it to a different checkpoint, check the mask token ID and that the reference frequencies match the tokenizer vocabulary. Appendix A.8 describes the combinations with efficient samplers.

### Hyperparameters

| Param | Meaning | Recommended |
|---|---|---|
| $\lambda$ (`--lambd`) | Positional bias strength: `0` = no bias, larger = stronger left-to-right | `0` (Sudoku), `0.25` (most tasks), `0.5` (Countdown) |
| $\alpha$ (`--alpha`) | In the released LLaDA code, caps confidence-weighted self-information before positional weighting | `10` |
| $p_{\mathcal{D}'}$ | Background frequency distribution from a reference corpus | see [`data/baseline`](data/baseline) |

<a id="citation"></a>
## 📌 Citation

If you find UNCODE useful, please cite:

```bibtex
@inproceedings{huang-etal-2026-empirical,
    title     = "Empirical Analysis of Decoding Biases in Masked Diffusion Models",
    author    = "Huang, Pengcheng and Liu, Tianming and Liu, Zhenghao and Yan, Yukun and Wang, Shuo and Xiao, Tong and Chen, Zulong and Sun, Maosong",
    booktitle = "Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
    year      = "2026",
    publisher = "Association for Computational Linguistics",
    url       = "https://aclanthology.org/2026.acl-long.311/",
    doi       = "10.18653/v1/2026.acl-long.311",
    pages     = "6853--6876",
}
```

<a id="contact"></a>
## 📧 Contact

Questions, suggestions, or bug reports are welcome — please open an issue or email **pengcheng.neu@outlook.com**.
