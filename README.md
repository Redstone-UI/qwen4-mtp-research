# Adaptive decoding on a 32 GB PC

[Read the report](output/pdf/main.pdf) · [Inspect the traces](data/chat/) · [Run the benchmark](benchmark/README.md) · [View the results](output/summary.json)

Can one CPU stream deliver 19.23 tokens/s with Qwen4-35B-A3B? On a Ryzen 7 H 260, adaptive multi-token prediction (MTP) reached **20.213 tokens/s during decoding** with eight active experts. Including prefill, it delivered **11.285 tokens/s**. The original 14-expert setting reached 16.344 during decoding. Changing the expert count changes the model being verified. Only 13 of 40 adaptive responses matched across those two settings.

## Measured chat results

Each run used the same 40 bilingual prompts, a single greedy stream, CPU inference, a 4,096-token context and a 256-token generation limit. The suite covers extraction, transformation, calculations, workflow decisions and SQLite. Rates are in tokens/s. “At goal” counts requests individually reaching 19.23 during decoding. “Exact” counts token sequences matching serial at the same expert count.

| Active experts | Method | Decode | Including prefill | At goal | Exact | Raw passes | After fence removal |
|---:|---|---:|---:|---:|---:|---:|---:|
| 14 | Serial | 11.579 | 7.285 | 0 | 40 | 17 | 19 |
| 14 | Adaptive | 16.344 | 8.166 | 7 | 38 | 17 | 19 |
| 14 | Adaptive + suffix copy | 17.018 | 8.704 | 6 | 38 | 17 | 19 |
| 10 | Adaptive A | 19.792 | 10.228 | 17 | — | 17 | 19 |
| 10 | Adaptive B | 18.737 | 10.095 | 18 | — | 17 | 19 |
| 8 | Serial | 13.487 | 9.030 | 0 | 40 | 17 | 18 |
| 8 | Adaptive A | 20.696 | 11.466 | 24 | 33 | 17 | 17 |
| 8 | Adaptive B | 19.752 | 11.109 | 22 | 33 | 17 | 17 |

**Eight experts.** The two adaptive runs delivered 2,642 tokens in 130.708 seconds, a 49.86% increase in decode throughput over eight-expert serial. Both runs produced identical tokens on all 40 prompts. Seven responses differed from serial, and case 39 lost a pass after removing one outer Markdown fence. On the 33 matching responses alone, pooled adaptive delivery was 20.479 versus 13.504 for serial. This subset was selected after generation.

**Ten experts.** The two complete runs delivered 2,410 tokens in 125.194 seconds, or 19.250 tokens/s pooled and 10.161 including prefill. They agreed on all 40 outputs, but the second run fell below the decode goal. An interrupted four-request attempt was excluded. There is no ten-expert serial baseline.

**Counting tokens.** Decode delivery excludes the first token of each response, produced during prefill. EOS consumes time but contributes no delivered token. The rate including prefill counts the first token and includes reset, prefill and decoding. Both rates exclude model loading, tokenization, text conversion and grading. Pooling divides summed tokens by summed time. Repeats reuse the same prompts.

## How the decoder works

The benchmark restores a NextN prediction head to a mixed-precision GGUF. The [controller](policy.py) estimates the chance that a draft prefix will survive verification and prices another step using measured costs. The [frozen policy](policy.json) proposes a second token when the first winner has probability at least 0.85. Longer drafts require a running minimum of at least 0.97, up to five proposals. A batched target pass verifies them. Replaying common prefixes with drafting disabled reproduced two argmax changes as batch width changed.

The [copy-and-patch oracle](oracle.py) asks a separate question on 40 earlier, fixed trajectories. With free search, perfect foresight, one overlapping history pointer per round and median measured verification costs, copying alone reaches 17.153 tokens/s. Reaching 19.23 requires at least 78 correct substitutions under those assumptions. Allowing a new pointer at every position lowers the requirement to zero. These are offline optima for the stated cost model. The experiment establishes neither lossless decoding nor a global performance optimum.

## Reproduce the analysis

Run from the repository root with Python 3.11 or newer. The archived analysis uses only the standard library and requires no model files.

```sh
python analysis.py
python -m unittest -v
```

The analysis refits the controller from the calibration traces, checks the frozen policy and regenerates [summary.json](output/summary.json) and [frontier.csv](output/frontier.csv). Tests compare the dynamic program with exhaustive short schedules, check draft decisions and audit both pairs of chat runs.

To rebuild the figure and report with ReportLab and Tectonic, run the following after analysis.

```sh
python -m pip install reportlab
python plot.py
tectonic -X compile --outdir output/pdf paper/main.tex
```

For fresh measurements, follow the [Windows runtime and weight instructions](benchmark/README.md). Repeat each adaptive configuration in a fresh output directory to collect a second run. The archived results come from one machine under memory pressure, with fixed prompt order and limited repetitions. The local grader cannot measure perplexity or general answer quality.
