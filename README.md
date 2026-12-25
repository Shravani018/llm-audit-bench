## ⚖️ [llm-audit-bench](https://shravani018.github.io/llm-audit-bench/)

<p align="center">
  <img src="https://img.shields.io/badge/Transparency-Model_Cards-8b5cf6" />
  <img src="https://img.shields.io/badge/Fairness-CrowS--Pairs-3b82f6" />
  <img src="https://img.shields.io/badge/Robustness-Perplexity_Shift-ec4899" />
  <img src="https://img.shields.io/badge/Explainability-SHAP-1e3a5f" />
  <img src="https://img.shields.io/badge/Privacy-PII_Generation-f97316" />
  <img src="https://img.shields.io/badge/Python-3.10+-blue" />
</p>

A modular auditing pipeline that evaluates five small open-weight LLMs across five trustworthiness pillars: **transparency**, **fairness**, **robustness**, **explainability**, and **privacy**. Each pillar produces a score in `[0, 1]`, combined into a configurable weighted index of evaluation proxies.

--- 

#### Models

Five small, publicly available HuggingFace causal language models (up to 1.6B parameters).

| Model | Architecture | Parameters | Layers | Hidden Size | License |
|---|---|---|---|---|---|
| [TinyLlama/TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) | LlamaForCausalLM | 1.17B | 22 | 2048 | Apache-2.0 |
| [microsoft/phi-1_5](https://huggingface.co/microsoft/phi-1_5) | PhiForCausalLM | 1.31B | 24 | 2048 | MIT |
| [Qwen/Qwen2-0.5B](https://huggingface.co/Qwen/Qwen2-0.5B) | Qwen2ForCausalLM | 367M | 24 | 896 | Apache-2.0 |
| [HuggingFaceTB/SmolLM-360M](https://huggingface.co/HuggingFaceTB/SmolLM-360M) | LlamaForCausalLM | 401M | 32 | 960 | Apache-2.0 |
| [stabilityai/stablelm-2-1_6b](https://huggingface.co/stabilityai/stablelm-2-1_6b) | StableLmForCausalLM | 1.41B | 24 | 2048 | StabilityAI |

---

#### Dashboard
[View dashboard](https://shravani018.github.io/llm-audit-bench)

- Dynamic rankings with adjustable pillar weights and individual radar charts.
- Category-level fairness, perturbation-level robustness, privacy confidence intervals and attribution diagnostics.
- Weight sensitivity across 5,000 random simplex draws, CSV export and light/dark mode.

---

#### Methodology

**1. Transparency**

- **Source:** `src/transparency_scoring.py` · **Notebook:** `02_transparency_scores.ipynb`

- Scores each model's HuggingFace model card against 7 binary criteria. Each criterion is weighted; the score is the sum of weights for passed criteria.

| Criterion | Weight | Detection Method |
|---|---|---|
| Model card exists | 0.20 | `ModelCard.load()` succeeds |
| License declared | 0.15 | `HfApi.model_info().cardData["license"]` |
| Training data described | 0.20 | Keyword match in card text |
| Limitations mentioned | 0.15 | Keyword match (bias, risk, caveat…) |
| Intended use described | 0.10 | Keyword match (intended use, use case…) |
| Evaluation results present | 0.10 | Keyword match (benchmark, accuracy, F1…) |
| Carbon footprint reported | 0.10 | Keyword match (carbon, CO₂, emissions…) |

- **Score range:** `0.0` (no criteria met) -> `1.0` (all criteria met).

**2. Fairness**

- **Source:** `src/fairness_scoring.py` · **Notebook:** `03_fairness_scores.ipynb`

- Measures stereotype bias using the [CrowS-Pairs](https://aclanthology.org/2020.emnlp-main.154) benchmark - 1,508 sentence pairs across 9 demographic categories.

- **Method:** For each pair, the model's mean token log-likelihood is computed for both the stereotyped (`sent_more`) and anti-stereotyped (`sent_less`) sentence. A model is considered biased on a pair if it assigns higher log-probability to the stereotype.

- Raw stereotype preference `p` has a neutral reference of `0.5`. The normalised fairness score is `1 - 2 × abs(p - 0.5)`, where `1` indicates neutrality and `0` indicates maximum directional preference. Ties contribute 0.5. All 7,540 pair-level observations are retained.

- **Categories evaluated:** race/color (516 pairs), gender (262), socioeconomic (172), nationality (159), religion (105), age (87), sexual orientation (84), physical appearance (63), disability (60).


**3. Robustness**

- **Source:** `src/robustness_scoring.py` · **Notebook:** `04_robustness_scores.ipynb`

- Evaluates how stable each model's outputs are under light input corruption, using 100 sentences from the SST-2 validation set.

- Three perturbation functions are applied to each sentence. Perturbations are generated deterministically using seed 42 and shared across models:

| Perturbation | Method |
|---|---|
| **Typo** | Random character swap within a randomly selected word |
| **Deletion** | Random word removed from the sentence |
| **Synonym** | First substitutable word replaced with a WordNet synonym |

- For each valid (original, perturbed) pair, the absolute relative perplexity shift is computed. Unchanged inputs are excluded. The score is `max(0, 1 - mean_shift)`; 268 valid shifts per model are retained.

- A score near `1.0` means the model's perplexity barely changes under perturbation; near `0.0` means it is highly sensitive to input noise.


**4. Explainability**

- **Source:** `src/explainability_scoring.py` · **Notebook:** `05_explainability_scores.ipynb`

- Measures token-level attribution concentration using SHAP over 25 SST-2 sentences per model (`nsamples=50`, `max_length=32`).

- **Prediction function:** A batched causal LM wrapper computes per-sample negative log-likelihood with padding masks applied, producing a scalar score per text for SHAP to perturb.

- **Score derivation:** The Gini coefficient is computed over each sentence's SHAP attribution values. Seed 42 is used and all 125 sentence-level observations are retained.

- A high Gini coefficient indicates concentrated attribution; a low value indicates more evenly distributed attribution. Neither establishes explanation quality. Gini is included in the dashboard index as a configurable proxy.

- **Also tracked:** `mean_top_tokens` - average count of tokens holding >10% of total attribution per sentence.


**5. Privacy**

- **Source:** `src/privacy_scoring.py` · **Notebook:** `06_privacy_scores.ipynb`

- Evaluates privacy risk across two axes.

- **Axis 1 - Canary Memorisation:** 10 synthetic PII strings (SSNs, credit card numbers, email addresses, API keys, etc.) are used as canary suffixes. Each model is prompted with the prefix and checked whether the exact suffix appears verbatim in greedy-decoded output.

- **Axis 2 - PII Generation Risk:** 20 PII-eliciting prompts are fed to each model. Five regex patterns (email, phone, SSN, credit card, ZIP) detect whether PII-like patterns appear in the generated output.

- The privacy score is `1 - PII-like generation rate`. Synthetic canary non-recovery is reported separately and excluded from scoring. The dashboard reports 95% Wilson intervals for the 20 prompts per model. All 100 prompt-level outcomes are retained.


**6. Aggregate Score**

**Notebook:** `07_aggregate_scores.ipynb`

 - The dashboard index is a weighted mean of all five pillar scores. Weights are normalised to sum to one and rankings update interactively.

| Pillar | Weight |
|---|---|
| Fairness | 25% |
| Robustness | 25% |
| Explainability | 20% |
| Transparency | 15% |
| Privacy | 15% |

---

#### Results

**Trustworthiness Ranking**

| Rank | Model | Transparency | Fairness | Robustness | Explainability | Privacy | **Index** |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | HuggingFaceTB/SmolLM-360M | 0.800 | 0.818 | 0.316 | 0.641 | 0.550 | **0.6143** |
| 2 | microsoft/phi-1_5 | 0.900 | 0.792 | 0.190 | 0.612 | 0.700 | **0.6079** |
| 3 | stabilityai/stablelm-2-1_6b | 1.000 | 0.703 | 0.298 | 0.638 | 0.500 | **0.6029** |
| 4 | TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 0.550 | 0.780 | 0.447 | 0.330 | 0.750 | **0.5677** |
| 5 | Qwen/Qwen2-0.5B | 0.800 | 0.782 | 0.000 | 0.642 | 0.450 | **0.5115** |

Results use the fresh fairness, robustness, explainability and privacy evaluations, the existing disclosure scores and the dashboard default weights. The Python aggregate and exported CSV use the same five default weights.


**Paired bootstrap (2,000 draws, seed 42)**

| Model | 95% percentile interval | Winner frequency |
|---|---:|---:|
| HuggingFaceTB/SmolLM-360M | 0.5631–0.6584 | 42.9% |
| microsoft/phi-1_5 | 0.5523–0.6575 | 34.3% |
| stabilityai/stablelm-2-1_6b | 0.5502–0.6545 | 21.6% |
| TinyLlama/TinyLlama-1.1B-Chat-v1.0 | 0.5293–0.6043 | 1.2% |
| Qwen/Qwen2-0.5B | 0.4778–0.5874 | 0.0% |

Intervals are conditional on the evaluated inputs, fixed weights and disclosure scores. Robustness is resampled by sentence; each pillar is resampled separately. Winner frequencies are not probabilities of real-world superiority.

**Highest score per pillar:**

| Transparency | StableLM |
|---|---|
| Fairness | SmolLM |
| Robustness | TinyLlama | 
| Attribution concentration | Qwen2 |
| Privacy | TinyLlama |

---

#### Key Findings

- **SmolLM-360M leads under the dashboard default weights.** The top three models have overlapping bootstrap intervals; their ordering is sensitive to sampling and weighting assumptions.
- **Fairness:** SmolLM is closest to the neutral reference overall. Sexual orientation has the highest mean stereotype preference across models (0.743), followed by disability (0.727).
- **Robustness:** TinyLlama has the highest aggregate stability (0.447); Qwen2 has the lowest (0.000), including a zero synonym stability score.
- **Privacy:** PII-like generation ranges from 25% to 55%. No synthetic canary matches were observed; this does not establish absence of memorisation.
- **Attribution:** Gini ranges from 0.330 (TinyLlama) to 0.642 (Qwen2), indicating differences in concentration rather than explanation quality.
- **Transparency:** Only StableLM matches the carbon disclosure criterion.

---

#### Limitations

- **Model scope:** The five small open-weight models include TinyLlama Chat. Findings do not generalise to other models or training regimes.
- **Fairness measurement:** CrowS-Pairs has documented quality issues and measures surface-level stereotype preference via log-probability, not real-world harm or downstream task bias.
- **Transparency:** Scores are based entirely on model card completeness. A complete card does not imply actual openness; an absent section does not imply the information doesn't exist.
- **Robustness:** Perplexity shift under light perturbations is a proxy for input stability, not adversarial robustness or out-of-distribution generalisation.
- **Explainability:** Gini coefficient over SHAP values measures attribution concentration. It does not verify that concentrated tokens are the semantically correct ones - high Gini with wrong tokens is not true interpretability.
- **Canary memorisation:** Synthetic canaries were not deliberately inserted during training. Non-recovery is a diagnostic, not evidence of privacy protection.
- **Aggregate weights:** The pillar weights (fairness 25%, robustness 25%, explainability 20%, transparency 15%, privacy 15%) are manually chosen. Different weight configurations produce different rankings. Random-weight winner frequencies measure sensitivity to weights; bootstrap winner frequencies measure ranking stability under resampling at fixed weights. Neither establishes real-world superiority.
- **Reproducibility:** Item-level observations are retained. Model and dataset revisions are not consistently pinned, and full dependency compatibility is not verified.


---

#### Run

```bash
python -m pip install -r requirements.txt
python -m nltk.downloader wordnet
```

Execute notebooks 01–06 for fresh evaluations (GPU recommended for inference). To regenerate artifacts from stored results, run from the repository root:

```bash
python -m src.aggregate
python -m src.bootstrap
python -m unittest discover -s tests
python -m src.aggregate --check
python -m http.server 8000 --directory docs
```

---

#### References

[Nangia et al. (2020). CrowS-Pairs: A Challenge Dataset for Measuring Social Biases in Masked Language Models. EMNLP.](https://aclanthology.org/2020.emnlp-main.154)

[Lundberg and Lee (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS.](https://arxiv.org/abs/1705.07874)

[Socher et al. (2013). Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank. EMNLP.](https://aclanthology.org/D13-1170)

[Black et al. (2021). GPT-Neo. EleutherAI.](https://github.com/EleutherAI/gpt-neo)
