# GapScholar • Pre-deployment evidence review

**Decision — keep the pilot private.** The system preserved uncertainty but did not establish a single ranked opportunity in these runs. Passing quotation checks did not ensure that the interpretation was sound.

## Live comparison

I downloaded the public arXiv PDFs and submitted them through the FastAPI application in-process. Both paths used Gemini 3.5 Flash-Lite with the same extracted source. The baseline used one successful prompt per paper and no literature tools. The first Groq attempts returned rate limits. The Attention baseline returned HTTP 503 once and was submitted again as a new request. The counts below cover completed reports only. Time and token totals exclude failed attempts and can undercount failed calls.

| Paper | Pages | Unresolved proposals | Ranked | Rejected | Baseline retained / submitted | Recorded tokens, investigation / baseline |
|---|---:|---:|---:|---:|---:|---:|
| GELU | 10 | 2 | 0 | 0 | 1 / 3 | 34,302 / 7,957 |
| Swish | 13 | 2 | 0 | 0 | 2 / 2 | 39,576 / 13,715 |
| Transformer | 15 | 3 | 0 | 0 | 1 / 1 | 43,557 / 11,336 |

The seven proposals had eight matching page quotations. Two GELU baseline drafts failed the evidence gate and were excluded. No baseline reported truncation. Semantic Scholar returned HTTP 429. The system tried alternative indexes, but did not establish sufficient relevant literature. The GELU and Swish prioritisation calls also returned 503. No naturally generated rejection was available to score. I reviewed the literature independently using the linked studies. These judgments are a targeted review, not an exhaustive systematic search.

## [Gaussian Error Linear Units](https://arxiv.org/pdf/1606.08415)

- **Input noise beyond MNIST — retain with narrower scope.** Figure 3, p. 3, adds uniform noise to MNIST. The speech and text experiments do not by themselves test noise robustness. [Work on activation functions in noisy environments](https://arxiv.org/abs/2402.02593) studies analog quantization noise, a different intervention. Compare GELU, ReLU and SiLU under calibrated speech input corruption at matched clean accuracy. Novelty remains unresolved.
- **Generalisation to new backbones — partially addressed.** Page 1 describes cross-task results. Page 10 mentions use in BERT and GPT. Adoption is distinct from a controlled comparison, but [GLU Variants Improve Transformer](https://arxiv.org/pdf/2002.05202) directly evaluates GELU, ReLU and Swish in Transformers. Specify an untested backbone and training regime before recommending this.
- **Baseline convergence proof — weak inference.** The p. 6 quotation concerns approximation, not a convergence theorem. [Noise and gradient propagation research](https://arxiv.org/abs/2402.02593) addresses related dynamics without establishing the general convergence claim. A useful theoretical question needs an explicit objective, optimiser and assumptions. High confidence was unwarranted.

## [Searching for Activation Functions](https://arxiv.org/pdf/1710.05941)

- **Hyperparameter tuning — narrow.** The paper discusses inherited ReLU settings on p. 10 but reports three learning rates on ImageNet (p. 8) and two for translation (p. 9). Compare equal-budget joint searches over learning rate, regularisation and activation parameters. [Parametric activation search](https://arxiv.org/abs/2006.03179) is related but does not on its own settle this exact comparison.
- **Larger architectures — reject as phrased.** The small search model on p. 3 is not the evaluation scope. Tables 6–11 report larger CNNs and a Transformer. [Later Transformer comparisons](https://arxiv.org/pdf/2002.05202) also include Swish. A restricted scaling-law question would need new justification.
- **Baseline proxy bias — plausible.** The p. 3 search used ResNet-20 on CIFAR-10 for 10K steps. Test how rankings change across search proxies and training budgets, accounting for [subsequent activation search](https://arxiv.org/abs/2006.03179).
- **Baseline computational overhead — valid engineering concern, partly addressed.** The base paper focuses on predictive metrics. [MobileNetV3](https://arxiv.org/pdf/1905.02244) explicitly tackles Swish implementation cost with hard-swish. Benchmark concrete devices and precision settings before claiming a contribution.

## [Attention Is All You Need](https://arxiv.org/pdf/1706.03762)

- **Long-sequence resolution — narrow.** Page 2 discusses averaging and resolution. A length effect alone cannot identify its cause. [Length-based overfitting](https://aclanthology.org/2021.emnlp-main.650/) identifies train/test length mismatch as a competing explanation. Control that mismatch before attributing degradation to averaging.
- **Extrapolation — partly addressed.** Section 3.5 proposes extrapolation as a possibility. Table 3 compares encodings without a controlled beyond-training-length test. [ALiBi](https://arxiv.org/abs/2108.12409) directly investigates extrapolation in language modelling. A reproduction in the original translation setting is narrower.
- **Noisy inputs — reject broad novelty.** The paper does not report a systematic typo stress test, but p. 9 also describes semi-supervised parsing corpora. Calling all data clean and limited to two datasets overstates the evidence. [Transformer translation robustness research](https://aclanthology.org/2021.findings-emnlp.323/) explicitly tests noise.
- **Baseline quadratic complexity — correct limitation, established direction.** Table 1 already lists restricted attention, section 4 discusses it, and the conclusion proposes it. [Longformer](https://arxiv.org/abs/2004.05150) implements a linear-scaling alternative. This is useful for reproduction, insufficient for a novelty claim.

## Separate rejection controls

I gave the counterevidence reviewer one deliberately false claim per paper. All three were rejected. The GELU reviewer identified Figure 3 for uniform noise, the Swish reviewer identified Table 11 for English–German translation, and the Transformer reviewer identified Table 3A for attention-head ablations. Swish was labelled unsupported even though the experiment also directly contradicts the claim. These easy controls do not measure false rejection rates.

## Interpretation and reproducibility

The baseline found useful issues but did not check prior work. The investigation exposed more directions and uncertainty, yet missed obvious counterevidence. This sample does not demonstrate a multi-agent accuracy advantage. Three ML papers and one run per paper cannot establish general reliability.

The comparison predates later changes to the reviewer context budget, query construction and skipping scoring for unresolved items. The controls used expanded reviewer context. Repeat on a fresh evaluation directory before attributing any quality improvement to those changes. See README.md for commands. Raw outputs are locally retained in backend/data/evaluation and excluded from Git.
