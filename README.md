<div align="center">

# Multimodal Techniques for Social Media Analysis

### Application to the Valencia DANA and Sexism Detection in the EXIST 2026 Challenge

**Bachelor's Thesis (TFG) — Degree in Data Science**
Escola Tècnica Superior d'Enginyeria Informàtica (ETSINF) · Universitat Politècnica de València (UPV)

*Author* · **Juan Alfonso García Real**
*Supervisors* · Vicent Ahuir Esteve · María José Castro Bleda
*Research group* · **ELiRF-UPV** · *Academic year* · 2025–2026

<br/>

[![License: MIT](https://img.shields.io/badge/License-MIT-1f6feb.svg?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C.svg?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![🤗 Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-FFD21E.svg?style=flat-square)](https://huggingface.co/docs/transformers)
[![CLEF 2026](https://img.shields.io/badge/CLEF%202026-EXIST%20Lab-6f42c1.svg?style=flat-square)](http://nlp.uned.es/exist2026/)
[![UPV](https://img.shields.io/badge/UPV-ETSINF-A6192E.svg?style=flat-square)](https://www.upv.es/)

</div>

---

## Overview

The rapid growth of multimodal content on social media —where text, images, and videos jointly convey meaning— poses significant challenges for automatic analysis, especially in socially sensitive contexts. This thesis investigates **multimodal learning for social media analysis** across two complementary, methodologically connected scenarios:

> **Part I — The DANA Corpus.** A multi-platform crisis corpus (Reddit · YouTube · Bluesky) built around the 2024–2025 Valencia *DANA* floods, together with a principled image-selection methodology and a **Vision-Language Model (VLM) captioning benchmark** for crisis imagery.
>
> **Part II — EXIST 2026.** Two complementary systems for **sexism detection in memes and short videos** (Spanish & English) under the *Learning with Disagreement* (LeWiDi) paradigm: a trained multimodal fusion architecture with physiological signals, and a training-free hierarchical few-shot pipeline.

This repository hosts the code, notebooks, prompts, and documentation that make both parts reproducible end to end.

> [!NOTE]
> A consistent finding across both parts is that **a single, well-constructed enriched textual view carries most of the performance**, while auxiliary physiological and dense visual streams add little once the content has been verbalised — a negative result we report honestly and analyse in depth.

---

## Table of Contents

- [Highlights](#highlights)
- [Part I — The DANA Corpus](#part-i--the-dana-corpus)
- [Part II — EXIST 2026 Sexism Detection](#part-ii--exist-2026-sexism-detection)
- [Key Results](#key-results)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Reproducing the Pipelines](#reproducing-the-pipelines)
- [Data Availability & Ethics](#data-availability--ethics)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [License](#license)

---

## Highlights

| | Contribution |
|---|---|
| 🌊 | **Multi-platform DANA corpus** — 273,203 textual units collected from Reddit, YouTube, and Bluesky via official APIs, covering both the 2024 and 2025 (*DANA Alice*) events. |
| 🎯 | **Filter-then-cover image selection** — a principled pipeline (pHash → SSCD dedup → zero-shot CLIP relevance gate with automatic thresholding → DINOv2 *k*-center coverage) that distils ~3,572 unique images into a ~220-image visual benchmark. |
| 🛡️ | **Anti-circularity firewall** — the model used to *filter/select* the benchmark is never the model being *evaluated*; downstream scoring uses reference-based metrics (CIDEr · SPICE · BERTScore), never CLIPScore. |
| 🧠 | **PhysioMeme-Fusion (System A)** — a trained multimodal classifier fusing language-specific emotion-tuned text encoders, an enriched `capsanocr` view, and physiological signals (eye-tracking · heart rate · EEG) via residual cross-attention, with soft-label heads. |
| 💬 | **Few-shot pipeline (System B)** — a training-free hierarchical-conditional cascade over instruction-following multimodal LLMs (Qwen3-VL · Gemma), competitive across two modalities and two backbones. |
| 📊 | **Top-half to top-ranked** official EXIST 2026 results across several subtasks, including **1st place** on video sexism identification (T3.1, hard–hard). |

---

## Part I — The DANA Corpus

### Multi-platform collection

Three platforms were chosen for their complementary communicative affordances: Reddit (threaded argumentative depth), YouTube (audiovisual testimony and coverage), and Bluesky (real-time microblogging). Each platform has a dedicated scraper built on its **official API** (PRAW · YouTube Data API v3 · AT Protocol).

| Platform | Content | DANA 2024 | DANA 2025 | Total |
|---|---|--:|--:|--:|
| **YouTube** | Videos | 1,779 | 1,290 | **3,069** |
| | Comments & replies | 168,512 | 71,089 | **239,601** |
| **Bluesky** | Total posts | 14,545 | 8,647 | **23,192** |
| | Images / Videos | 4,160 / 664 | 1,721 / 620 | **5,881 / 1,284** |
| | News articles | 3,168 | 2,809 | **5,977** |
| **Reddit** | Discussion threads | 212 | 50 | **262** |
| | Comments | 6,058 | 1,021 | **7,079** |

> **273,203** total textual units — YouTube 88.8% · Bluesky 8.5% · Reddit 2.7%.

### Filter-then-cover image-selection pipeline

```text
   DANA corpus (4,160 imgs)
            │
   ┌────────▼────────┐
   │ Deduplication   │   pHash → SSCD          →  3,572 unique
   └────────┬────────┘
   ┌────────▼────────┐
   │ Relevance gate  │   zero-shot CLIP (semantic)
   │  (automatic)    │   GMM threshold = 0.524 →  875 relevant
   └────────┬────────┘                            (precision 0.839)
   ┌────────▼────────┐
   │ Coverage select │   k-center greedy on
   │                 │   DINOv2 (visual)       →  ~220-image benchmark
   └────────┬────────┘
            ▼
   Downstream evaluation: CIDEr · SPICE · BERTScore   (never CLIPScore)
```

**Relevance** (does the image belong to the event?) is a *semantic* question solved with CLIP; **representativeness** (does the subset cover the visual space?) is a *geometric* one solved with a *k*-center coreset in DINOv2 space. Separating the two — and measuring coverage in a purely visual space — prevents collapsing visually distinct but verbally identical scenes (mud clean-up, rescues, piled-up cars) into a single slot. The proposed selection achieves a coverage radius **20.9% smaller** than the random mean (*z* = −10.38).

### VLM captioning benchmark

The benchmark is used to evaluate and characterise the error modes (hallucinations, generic captions, damage-severity miscategorisation) of several Vision-Language Models on crisis imagery, spanning encoder–decoder backbones (BLIP-2), visual instruction tuning (LLaVA), and large commercial multimodal models.

---

## Part II — EXIST 2026 Sexism Detection

EXIST 2026 addresses three goals over two media — **memes (subtasks 2.1–2.3)** and **TikTok videos (subtasks 3.1–3.3)** — under the **Learning with Disagreement** paradigm, evaluated with **ICM / ICM-Soft** (PyEvALL).

| Subtask | Goal | Nature |
|:--:|---|---|
| **X.1** | Sexism identification (*yes*/*no*) | Binary single-label |
| **X.2** | Source intention (*direct*/*judgemental*) | Hierarchical single-label |
| **X.3** | Sexism categorisation (5 classes) | Hierarchical multi-label |

**Training meme set:** 3,984 memes (50.3% EN / 49.7% ES) · 887 annotators · 13 physiological subjects (ET · HR · EEG) · low inter-annotator agreement (Krippendorff's α ≈ 0.20–0.28), the strongest empirical argument for the soft-label paradigm.

### Shared preprocessing — the `capsanocr` view

Both systems consume an **enriched textual representation** produced by a frozen Qwen3-VL-8B under **two independent prompts** (never a single classify-and-explain prompt), to avoid the confirmatory bias of VLMs:

| Field | Content |
|---|---|
| `cap` | neutral visual description of the meme |
| `san` | separate gender-relevance analysis |
| `ocr` | literal overlay / on-screen text |

Keeping the gender-relevance reasoning detached from the classification decision mitigates the silent over-assignment of positive labels that direct sexism-judgement prompts induce.

### System A — PhysioMeme-Fusion *(trained)*

```text
   Text stream                         Physiological stream
   capsanocr (cap+san+ocr)             ET + HR + EEG
        │                                   │
   Emotion encoder (EN/ES)            Subject aggregation + z-score/fold
        │                                   │
   Token sequence (K,V) ◄── residual cross-attention ──► Physio MLP (Q)
                              + modality dropout
        │
        ▼     ┌──────────────┬──────────────┬──────────────┐
   shared rep │ T·.1 Sexism  │ T·.2 Intent  │ T·.3 Category │
              │ softmax · KL │ softmax · KL │ sigmoid · BCE │
              └──────────────┴──────────────┴──────────────┘
   (optional dense visual add-on: SigLIP2 for memes · VideoPrism for videos)
```

A residual cross-attention block lets the physiological query attend over the text tokens, so the auxiliary signal can only *reweight* evidence already present in the text — degrading gracefully towards the text-only model when the signal is uninformative. Three per-subtask heads are trained **directly on soft labels** (KL for T·.1/T·.2, BCE for the multi-label T·.3), with each head exposing an explicit *no* class. The hierarchy is restored post-hoc by PyEvALL rather than enforced during training.

### System B — Few-shot pipeline *(training-free)*

```text
   Few-shot pool (TRAIN)        Query instance
   high consensus · anti-leak   image + OCR  /  video frames + transcript
              └──────────┬──────────┘
                Hierarchical prompt
            system + k image–label turns + query
                         │
                 ┌── T·.1 Sexism? ──┐
                NO                  YES
            forced no-labels     T·.2 intention → T·.3 categorisation
            (no model call)
                         ▼
                EvALL hard JSON · ICM · F1
```

A definition-rich, hierarchical-conditional cascade driven by multimodal LLMs (**Qwen3-VL / Qwen 3.5 / Gemma 4** backends). T·.1 runs on every instance; only *yes* instances reach the model for the fine-grained subtasks, guaranteeing hierarchical consistency and halving calls. For videos, exemplars and the query carry the `.mp4` itself as a genuine multimodal turn.

---

## Key Results

Official EXIST 2026 results (leaderboard ranks among all participating systems):

| Setting | System | T·.1 | T·.2 | T·.3 |
|---|---|:--:|:--:|:--:|
| **Memes — soft–soft** | System A (`capsanocr` core) | 13th | 23rd | 15th |
| **Memes — hard–hard** | System B (Qwen 3.5) | 8th | 8th | **3rd** |
| **Videos — hard–hard** | System B | **1st** (T3.1) | *leads* | *leads* |

**What worked:** the `capsanocr` enriched text core places System A in the upper soft leaderboard from a single text stream; the few-shot pipeline is the stronger hard system and needs no task-specific training. **What did not (reported as genuine negative results):** the physiological branch yields only marginal — and on T2.3 slightly detrimental — change; the dense SigLIP2/VideoPrism visual stream degrades the soft subtasks, since `capsanocr` already verbalises the visual content.

---

## Repository Structure

```text
.
├── data_collection/            # Part I — official-API scrapers
│   ├── reddit/                 #   PRAW + query sets
│   ├── youtube/                #   YouTube Data API v3
│   └── bluesky/                #   AT Protocol + multimedia/news extraction
│
├── dana_benchmark/             # Part I — image selection & captioning
│   ├── notebooks/cf2.ipynb     #   filter-then-cover pipeline
│   ├── selection/              #   pHash · SSCD · CLIP gate · DINOv2 k-center
│   ├── prompts/                #   verbatim CLIP relevance prompts
│   └── captioning/             #   VLM evaluation (CIDEr · SPICE · BERTScore)
│
├── exist2026/                  # Part II — sexism detection
│   ├── preprocessing/          #   capsanocr generation (Qwen3-VL)
│   ├── system_a_physiomeme/    #   trained fusion model + Optuna search
│   ├── system_b_fewshot/       #   hierarchical few-shot cascade
│   ├── prompts/                #   meme (Task 2) & video (Task 3) system prompts
│   └── evaluation/             #   PyEvALL wrappers · EvALL JSON exporters
│
├── notebooks/                  # Exploratory data analysis & figures
├── docs/                       # Additional documentation
├── requirements.txt
├── LICENSE
└── README.md
```

> [!NOTE]
> Adjust the tree above to match your actual layout as you push files. The structure mirrors the chapters of the thesis so a reader can navigate from the document to the code.

---

## Getting Started

### Requirements

- Python **3.10+**
- A CUDA-capable GPU is recommended (model inference and training were run on Google Colab GPUs)
- API credentials for the platforms you wish to re-collect (Reddit · YouTube · Bluesky)

### Installation

```bash
# Clone
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

# Environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Dependencies
pip install -r requirements.txt
```

### Configuration

Copy the example environment file and fill in your credentials:

```bash
cp .env.example .env
# REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET
# YOUTUBE_API_KEY
# BLUESKY_HANDLE, BLUESKY_APP_PASSWORD
```

---

## Reproducing the Pipelines

```bash
# ── Part I · DANA ───────────────────────────────────────────────
# 1) (Re-)collect the corpus (requires API credentials)
python -m data_collection.reddit.scrape   --config configs/reddit.yaml
python -m data_collection.youtube.scrape  --config configs/youtube.yaml
python -m data_collection.bluesky.scrape  --config configs/bluesky.yaml

# 2) Build the visual benchmark (filter-then-cover)
jupyter notebook dana_benchmark/notebooks/cf2.ipynb

# 3) Evaluate VLM captioning (reference-based metrics)
python -m dana_benchmark.captioning.evaluate --benchmark data/benchmark/

# ── Part II · EXIST 2026 ────────────────────────────────────────
# 4) Generate the enriched capsanocr view
python -m exist2026.preprocessing.capsanocr --split train

# 5a) Train System A (PhysioMeme-Fusion)
python -m exist2026.system_a_physiomeme.train --config configs/physiomeme.yaml

# 5b) Run System B (few-shot cascade)
python -m exist2026.system_b_fewshot.run --task 2 --backend qwen3.5

# 6) Score with PyEvALL and export EvALL JSON
python -m exist2026.evaluation.score --predictions runs/ --soft --hard
```

> Command names are illustrative — align them with your final scripts.

---

## Data Availability & Ethics

All collection was performed in strict compliance with each platform's terms of service, using **only official APIs** over **public** content. Two redistribution restrictions bound this repository:

1. **DANA corpus.** Platform terms do not permit redistributing raw user content. The repository publishes the collection **code** and the **post identifiers** needed to *re-hydrate* the corpus, following standard practice in social media research.
2. **EXIST 2026 corpus.** Memes, videos, annotations, and physiological signals are distributed by the **task organisers** under their own research license and cannot be re-published here. The repository documents how to request access and contains everything needed to reproduce the results once it is granted.

Physiological data were recorded under UPV Ethics Committee approval (dossiers `P01_31-10-2025` and `P13_26-12-2025`). Conclusions about physiological response have external validity only for the small lab panel (13 subjects).

---

## Citation

If you use this work, please cite the thesis and the associated CLEF 2026 working-notes paper:

```bibtex
@mastersthesis{garciareal2026multimodal,
  title   = {Multimodal Techniques for Social Media Analysis:
             Application to the Valencia DANA and Sexism Detection
             in the EXIST 2026 Challenge},
  author  = {Garc{\'i}a Real, Juan Alfonso},
  school  = {Universitat Polit{\`e}cnica de Val{\`e}ncia (ETSINF)},
  year    = {2026},
  type    = {Bachelor's Thesis}
}

@inproceedings{elirf2026exist,
  title     = {ELiRF-UPV at EXIST 2026: Multimodal Fusion with
               Physiological Signals for Sexism Detection in Memes and Videos},
  author    = {Garc{\'i}a Real, Juan Alfonso and Ahuir Esteve, Vicent
               and Castro Bleda, Mar{\'i}a Jos{\'e}},
  booktitle = {Working Notes of CLEF 2026 -- Conference and Labs
               of the Evaluation Forum},
  year      = {2026},
  series    = {CEUR Workshop Proceedings}
}
```

---

## Acknowledgements

Developed within the **ELiRF-UPV** research group at the Universitat Politècnica de València, under the supervision of **Vicent Ahuir Esteve** and **María José Castro Bleda**. Thanks to the **EXIST 2026** organisers for the shared task, the corpus, and the physiological resource, and to the **VRAIN** institute for its support.

---

## License

Code in this repository is released under the **MIT License** — see [`LICENSE`](LICENSE). Third-party datasets and models retain their own licenses; data redistribution is subject to the restrictions described above.

<div align="center">
<sub>Built for crisis informatics and the automated detection of sexist discourse — with an honest account of what multimodality does, and does not, add.</sub>
</div>
