# gavel: TideOS Eval Kit (Tool 9)

<div align="center">

**Align your LLM judge like a binary classifier: 100+ hand-labeled examples, stratified train/dev/test splits, critique-before-verdict ordering, pinned model checks, TPR/TNR scoring, and Rogan-Gladen prevalence debiasing.**

[![CI](https://github.com/TechTideOhio/gavel/actions/workflows/ci.yml/badge.svg)](https://github.com/TechTideOhio/gavel/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/TechTideOhio/gavel?color=blue&label=release)](https://github.com/TechTideOhio/gavel/releases/latest)
[![License: MIT](https://img.shields.io/badge/License-MIT-emerald.svg)](LICENSE)
[![Rust: 2021 / 1.82+](https://img.shields.io/badge/Rust-2021%20%2F%201.82%2B-orange.svg)](Cargo.toml)
[![Zero-FFI](https://img.shields.io/badge/Dependencies-Zero--FFI%20Pure%20Rust-purple.svg)](Cargo.toml)

[Quickstart](#60-second-quickstart) | [Why gavel?](#why-gavel) | [Prevalence Distortion Table](#uncalibrated-judge-mirage-vs-rogan-gladen-true-prevalence) | [Architectural Foundations](#architectural-foundations--engineering-syntheses) | [Feature Matrix](#feature-comparison-matrix) | [The Complete TideOS Eval Kit](#the-complete-tideos-eval-kit) | [About](#about) | [Contributing](CONTRIBUTING.md)

</div>

---

## Why gavel?

Deterministic assertions (`Tools/assay`, Layers 1 to 5) verify schemas, required fields, forbidden secrets, bounded execution, and Row-Level Security policies in milliseconds. However, residual qualitative properties (such as clarifying question quality, postmortem root-cause explanations, or code comment clarity) require an LLM-as-a-Judge (Layer 6).

In production, naive LLM judges fail silently because teams treat them as informal prompt helpers rather than calibrated binary classifiers:

> "Align your LLM judge like a classifier. Hand-label 100+ examples as pass/fail. Split into train/dev/test. Iterate on the judge prompt using dev, then report TPR and TNR on test. Use binary outputs with a written rubric, require a short critique before the verdict, and pin the judge model version."

### Core LLM Judge Failure Modes
1. **Uncalibrated Prevalence Mirage**: When a judge has imperfect specificity (TNR < 1.0) and sensitivity (TPR < 1.0), raw observed pass rates massively distort true product quality. A judge with TPR=0.85 and TNR=0.75 inflates a true 20.0% pass rate to an apparent 37.0% pass rate.
2. **Autoregressive Verdict Rationalization**: When the verdict token is emitted first (`{"verdict": "PASS", "critique": "..."}`), the model anchors immediately on its first sampled token and spends the critique rationalizing that choice instead of deliberating.
3. **Data Leakage & Contamination**: Teams tune judge prompts and few-shot examples on the same examples used to report accuracy, producing inflated demo evaluations that collapse on production data.
4. **Floating Model Weight Drift**: Calling unpinned model aliases like `gpt-4o` or `claude-3-5-sonnet` subjects evaluations to silent supplier updates, invalidating historical baselines.
5. **Vague Likert Scales**: 1-to-5 scales exhibit extreme variance, token bias, and zero inter-annotator agreement. Binary pass/fail decisions with written rubrics eliminate rating ambiguity.

```mermaid
flowchart LR
    H["100+ Hand-Labeled Examples\n(Human Ground Truth: PASS / FAIL)"] --> S["Deterministic Stratified Split\nTrain (20%) | Dev (40%) | Test (40%)"]
    S --> TR["Train Split\nFew-Shot Examples Only"]
    S --> DV["Dev Split\nPrompt & Rubric Iteration"]
    S --> TS["Held-Out Test Vault\nLocked Final Audit"]
    TR --> J["Pinned Binary Judge\nWritten Rubric + Critique-Before-Verdict"]
    DV --> J
    J --> TS
    TS --> RG["Rogan-Gladen Estimator\nTrue Prevalence + 95% Bootstrap CI"]
```

---

## Uncalibrated Judge Mirage vs Rogan-Gladen True Prevalence

When an uncalibrated judge (e.g. TPR = 0.85, TNR = 0.75) evaluates an unlabeled production run, the observed pass rate $p_{\text{obs}}$ diverges drastically from the true underlying capability $\theta^*$:

| True Prevalence ($\theta^*$) | Uncalibrated Observed Pass Rate ($p_{\text{obs}}$) | Absolute Distortion ($\Delta_{\text{bias}}$) | Rogan-Gladen Corrected ($\hat{\theta}_{\text{RG}}$) | Operational Diagnosis |
|:---:|:---:|:---:|:---:|---|
| **5.0%** | **28.0%** | +23.0% | 5.0% | False Confidence Trap: catastrophic defect rate masked |
| **10.0%** | **31.0%** | +21.0% | 10.0% | 3x phantom pass rate due to 25% false positive rate |
| **20.0%** | **37.0%** | +17.0% | 20.0% | Severe prevalence inflation in early release |
| **40.0%** | **49.0%** | +9.0% | 40.0% | Coin-flip illusion across borderline features |
| **60.0%** | **61.0%** | +1.0% | 60.0% | Crossing point where false positives balance false negatives |
| **80.0%** | **73.0%** | -7.0% | 80.0% | Capability under-reporting due to 15% false negative rate |
| **95.0%** | **82.0%** | -13.0% | 95.0% | False Alarm Trap: mature feature penalized by judge fatigue |

---

## Architectural Foundations & Engineering Syntheses (Alex Cinovoj / TechTideAI)

`gavel` incorporates Alex Cinovoj's three core engineering pillars for classifier-calibrated LLM judges:

### 1. Extreme Craft & Desktop Ergonomics (Alex Cinovoj)
- **Sub-2 MB Standalone Binary**: Compiled to `1.78 MB` with `opt-level = "z"`, `lto = true`, and `strip = true`.
- **Snappy Terminal UX**: Zero Python runtime, zero Docker requirement, and sub-10ms offline execution.
- **Audio Notification**: Emits `\x07` terminal alert the instant a gate, leakage check, or critique-before-verdict check trips.
- **Desktop Ergonomics**: Clean ASCII tables with `gavel table` displaying judge prevalence distortion physics without fluff.

### 2. Production vs Demo Observability (Alex Cinovoj)
- **W3C OpenTelemetry / OpenInference Export**: Generates compliant trace spans with `eval.judge_tpr`, `eval.judge_tnr`, `eval.youden_j`, `eval.cohen_kappa`, and `eval.rogan_gladen_prevalence`.
- **Dev-to-Test Generalization Gap**: Tracks $\Delta J = J_{\text{dev}} - J_{\text{test}}$ to immediately detect prompt overfitting on dev before evaluating test.
- **Economic Misclassification Modeling**: Quantifies the cost trade-off between judge token consumption and production false-positive risk.

### 3. Mathematical Rigor & Provenance Ledgers (Alex Cinovoj)
- **Rogan-Gladen (1978) Debiasing**: Inverts the linear sensor model $\hat{\theta}_{\text{RG}} = \frac{p_{\text{obs}} + \text{TNR} - 1}{\text{TPR} + \text{TNR} - 1}$ with non-parametric bootstrap 95% confidence intervals ($B = 2000$).
- **Sequential Merkle Judgment Chaining**: Every labeled example and score is chained via $H(\text{prev\_hash} \parallel \text{payload})$ with domain tag `b"tideos-gavel-judgment-v1\0"`.
- **sha256-framed-v1 Lockfiles**: Domain-separated, length-prefixed cryptographic lockfiles prevent tampering with rubric criteria, test datasets, or calibration bounds.
- **Exhaustive Regime Classification**: Classifies judges into `CalibratedClassifier`, `SensitivityDeficit`, `SpecificityDeficit`, `DevOverfitDrift`, `SplitContaminationBlocked`, `CritiqueOrderBlocked`, `UnpinnedModelBlocked`, and `InsufficientCorpusBlocked`.

---

## Feature Comparison Matrix

| Capability | `gavel` (TideOS) | LangSmith / Tracing | Promptfoo | PyTest / Unit Tests |
|---|:---:|:---:|:---:|:---:|
| **100+ Labeled Corpus Enforcement** | **Yes** (Fail-closed) | No | No | No |
| **Stratified Train/Dev/Test Splits** | **Yes** (Built-in PRNG) | Manual | Manual | No |
| **Zero Data Leakage Firewall** | **Yes** (Hash audit) | No | No | No |
| **Critique-Before-Verdict Byte Check** | **Yes** (Offset audit) | No | Partial | No |
| **Pinned Model & Temp=0 Enforcement** | **Yes** (Regex audit) | No | No | No |
| **TPR, TNR & Youden J on Held-Out Test**| **Yes** (Automated) | Metrics only | No | No |
| **Rogan-Gladen Prevalence Debiasing** | **Yes** (Bootstrap CI) | No | No | No |
| **Sequential Merkle Provenance Chaining**| **Yes** (SHA-256) | Run IDs | No | No |
| **Single Standalone Static Binary** | **Pure Rust** (<2.0 MB) | Cloud SaaS | Node.js runtime | Python runtime |

---

## Core Capabilities

1. **100+ Labeled Ground Truth Firewall**:
   Refuses to calibrate or gate any judge without at least 100 hand-labeled examples containing verified human annotations and reasoning.
2. **Deterministic Stratified Partitioning**:
   Partitions labeled datasets into `train` (20%), `dev` (40%), and `test` (40%) preserving class balance using a self-contained `SplitMix64` PRNG.
3. **Data Leakage & Contamination Firewall**:
   Audits few-shot prompt IDs and content hashes across partitions, failing closed if any `dev` or `test` item is embedded in the prompt.
4. **Critique-Before-Verdict Structural Audit**:
   Verifies that the serialized response places the `"critique"` field strictly before the `"verdict"` field, enforcing deliberation before commitment.
5. **Pinned Model Snapshot & Zero-Temperature Gate**:
   Rejects unpinned model aliases (`gpt-4o`, `claude-3-5-sonnet`, `*-latest`) and non-zero temperatures.
6. **Held-Out Confusion Matrix & Alignment Metrics**:
   Reports $\text{TPR}$, $\text{TNR}$, $\text{FPR}$, $\text{FNR}$, Youden's $J$, Cohen's $\kappa$, and $\text{MCC}$ on the held-out `test` split with Wilson 95% confidence intervals.
7. **Rogan-Gladen (1978) Prevalence Bias Correction**:
   Corrects raw observed pass rates from production runs using measured sensor accuracy, outputting honest debiased prevalence estimates with 95% bootstrap confidence intervals.
8. **sha256-framed-v1 Cryptographic Lockfiles**:
   Pins test suites, rubric texts, dataset roots, and calibration targets with domain-tagged length-prefixed SHA-256 digests (`gavel lock` / `gavel verify`).
9. **Zero Em-Dash & Soft Factory Hygiene**:
   Enforces strict typography (zero em-dashes and zero en-dashes) and 8-point repository hygiene.

---

## 60-Second Quickstart

### 1. View the Uncalibrated Judge Distortion Table
```bash
gavel table
```

### 2. Scaffold a Starter Soft Factory Pack
```bash
gavel init --pack softfactory --out packs/softfactory.toml
```

### 3. Partition Raw Labeled Data into Train/Dev/Test
```bash
gavel split --input raw_labels.jsonl --out dataset_split.jsonl --seed 42
```

### 4. Calibrate Judge and Gate Held-Out Test Accuracy
```bash
gavel calibrate --suite packs/softfactory.toml --case sf-vsp-rls-explanation-judge
```

### 5. Correct Raw Production Pass Rate with Rogan-Gladen Debiasing
```bash
gavel debias --tpr 0.958 --tnr 0.917 --observed-passes 140 --total 500
```

### 6. Verify Lockfile and Suite Integrity
```bash
gavel check --suite packs/softfactory.toml --root . --lock packs/softfactory.lock.json
```

### 7. Audit Repository Hygiene
```bash
gavel repo .
```

---

## The Complete TideOS Eval Kit

gavel is Tool 9 in the 15-tool TideOS evaluation stack, orchestrated by [innacle](https://github.com/TechTideOhio/binnacle):

| # | Tool | Crate | Companion Skill | Binary | Primary Evaluation Role |
|---|---|---|---|---|---|
| **1** | [reval](https://github.com/TechTideOhio/reval) | reval | trace-error-analysis | 2.07 MB | Trace Error Analysis (Open/Axial Coding), Rubric Gates & MCP Server |
| **2** | [gild](https://github.com/TechTideOhio/gild) | gild | golden-dataset-contract | 2.46 MB | Golden Dataset Governance, Schema Validation & Versioning |
| **3** | [tessel](https://github.com/TechTideOhio/tessel) | tessel-eval | synthetic-eval-dimensions | 1.97 MB | Combinatorial Synthetic Scenario Generator (Pairwise Covering Arrays) |
| **4** | [assay](https://github.com/TechTideOhio/assay) | assay-eval | deterministic-assertions-first | 2.09 MB | Deterministic Assertions First (Layers 1-5) & In-Memory RLS |
| **5** | [tide-rill](https://github.com/TechTideOhio/tide-rill) | tide-rill | offline-retrieval-faithfulness | 1.54 MB | Offline Retrieval Ranking & Context Faithfulness |
| **6** | [keel](https://github.com/TechTideOhio/keel) | keel-eval | trajectory-evals | 1.91 MB | Agent Trajectory Alignment & Step Efficiency (14 vs 3 calls) |
| **7** | [temper](https://github.com/TechTideOhio/temper) | temper-eval | pass-k-reliability | 0.89 MB | Multi-Trial Reliability (pass@k vs pass^k at Real Temperature) |
| **8** | [parley](https://github.com/TechTideOhio/parley) | parley-eval | simulated-user-evals | 1.77 MB | Simulated Users for Multi-Turn State, Memory & Policy Evals |
| **9** | **[gavel](https://github.com/TechTideOhio/gavel)** | **gavel-eval** | llm-judge-calibration | 1.78 MB | **Classifier-Calibrated LLM Judge, TPR/TNR & Rogan-Gladen Debiasing** |
| **10** | [poise](https://github.com/TechTideOhio/poise) | poise-eval | pairwise-judge-bias | 1.89 MB | Pairwise A/B Position Bias Control, Length Capping & LC-WinRate |
| **11** | [plumb](https://github.com/TechTideOhio/plumb) | plumb-eval | paired-statistical-significance | 0.85 MB | Paired Statistical Significance, Bootstrap BCa, Exact McNemar & TOST |
| **12** | [weir](https://github.com/TechTideOhio/weir) | weir-eval | eval-harness | 1.76 MB | CI Deployment Regression Gate, Per-Category Thresholds & PR Reporting |
| **13** | [eddy](https://github.com/TechTideOhio/eddy) | eddy-eval | online-evals-production | 0.92 MB | Online Production Evals, Hash Sampling, CUSUM Drift & Shadow Replay |
| **14** | [tare](https://github.com/TechTideOhio/tare) | tare-eval | cost-latency-economics | 0.86 MB | First-Class Cost & Latency Metrology, Tokens/Req, CPST & Pareto Gating |
| **15** | [tether](https://github.com/TechTideOhio/tether) | tether-eval | close-the-loop-evals | 1.92 MB | Continuous Production Failure Ingest, Regression Harvesting & Model Release Gate |

---

## About

`gavel` is developed by Alex Cinovoj and the engineering team at [TechTide AI](https://techtideai.io) as part of the TideOS Eval Kit.

For enterprise evaluations, custom agent harnesses, and autonomous development infrastructure, visit [techtideai.io](https://techtideai.io).

---

## License

MIT License. Copyright (c) 2026 [TechTide AI](https://techtideai.io).
