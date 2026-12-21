# Cheapest adaptation of a small LLM for Kazakh–Russian customer complaints: few-shot vs LoRA vs QLoRA

DSSC5113 final project, Option C. Report: `report.pdf`.


### Research question
Which adaptation gives the best quality per unit of compute for Kazakh and Russian customer complaints: prompting, LoRA, or LoRA with 4-bit quantization?

### Hypothesis (written before the experiments)
Russian replies will hallucinate less than Kazakh ones. QLoRA will give the best quality per unit of compute.

## Data

| Set | Size | Source |
| :--- | :---: | :--- |
| **Train** | 2,135 | Wildberries feedbacks + KazSAnDRA (market domain) + synthetic `late` / `mixed` examples |
| **Validation** | 198 | own Kaspi.kz scrape |
| **Test** | 202 (63 ru / 64 kk / 75 mixed) | own Kaspi.kz scrape |

- Real rows have `is_synthetic=False`; synthetic rows (250 `late` and 195 `mixed` before cleaning, generated or rewritten by Gemini) have `is_synthetic=True`. Synthetic data is used **only in train**.
- Train was capped at 200 rows per language × problem_type; 60 train rows with cosine similarity ≥ 0.5 to a validation/test text were removed.
- Validation and test contain all `mixed` and `late` reviews found in the scrape, so their class mix is not the natural one.
- Labels: Gemini (`gemini-3.1-flash-lite`) pre-filled all labels and train replies with a fixed prompt (`datasets.ipynb`). Validation/test labels were then corrected by hand. <!-- CONFIRM: say how many rows you corrected (e.g. "all 202 test rows, N changed") and whether train labels were only spot-checked (N rows). -->

## Task and output format

Input: a customer complaint (Kazakh, Russian or mixed). Output: a JSON object followed by a short polite reply on a new line.

```
{"product": "...", "problem_type": "...", "customer_request": "...", "language": "..."}
<short polite reply in the complaint's language (Kazakh if it contains any Kazakh)>
```

| Field | Allowed values |
| :--- | :--- |
| `product` | electronics, appliances, clothing_shoes, accessories, health_beauty, kids_goods, furniture_home, sports_leisure, auto_repair, stationery_books, other |
| `problem_type` | damaged, wrong_item, missing_part, late, poor_quality, other |
| `customer_request` | refund, exchange, delivery, *(empty string = no request)* (train also contains 6 `repair` and 1 `other`) |
| `language` | kk (Kazakh only), ru (Russian only), mixed (both) |

## Labeling rules

One label per field. If a complaint contains several problems, the first matching item in this order wins (this is the order given to the LLM labeler):
`missing_part` > `wrong_item` > `damaged` > `poor_quality` > `late` > `other`.

| `problem_type` | Rule | Example |
| :--- | :--- | :--- |
| `missing_part` | a physical part of the set is absent (not a missing feature) | "нет в комплекте одной детали задней стенки" |
| `wrong_item` | wrong product, colour, size or set; a measurable parameter differs from the description | "заказывала белый, привезли фисташкового цвета" |
| `damaged` | arrived broken, torn, cracked, leaking, not working; or broke at first use / in the first day; or just "broke" with no time given | "микрофон в первый же день перестал работать" |
| `poor_quality` | worked for some time (days, weeks, months) and then broke or wore out; or weak, thin, does not do its job | "качество планшета оставляет желать лучшего" |
| `late` | the main complaint is a delivery delay | "жеткізу 5 күнге кешігіп келді" |
| `other` | size or fit that did not suit the customer (no mismatch with the description), smell, colour or taste preference, installation, courier or service, vague "did not like", missing feature (no app) | "өлшемі кішкентай", "иісі ұнамады" |

<!-- CONFIRM: these rules are the ones in the labeling prompt. If you corrected val/test by hand with different rules (e.g. size complaints -> wrong_item, other priority order), either change this table or state the difference here, because train and test would then follow different conventions. -->

- `customer_request`: `refund` / `exchange` / `delivery` only if the customer asks explicitly (e.g. "верните деньги"); otherwise empty. "Don't buy" is not a request.
- `language`: `kk` = Kazakh (a single Russian loanword such as "размер" does not make it mixed); `mixed` = at least two Russian words in Russian form or a whole Russian phrase; `ru` = no Kazakh.
- `product` for Kaspi rows is taken from the marketplace category (the text often does not name the item); for WB and KazSAnDRA it was assigned by the LLM and mapped to the same list:

| `product` | Kaspi categories |
| :--- | :--- |
| electronics | Smartphones and gadgets, Computers, TV_Audio |
| appliances | Home equipment |
| clothing_shoes | Fashion, Shoes |
| accessories | Jewelry and Bijouterie, Fashion accessories |
| health_beauty | Beauty care, Pharmacy |
| kids_goods | Child goods |
| furniture_home | Furniture, Home |
| sports_leisure | Sports and outdoors, Leisure |
| auto_repair | Car goods, Construction and repair |
| stationery_books | Office and school supplies |
| other | Pet goods, Gifts and party supplies |

Replies (train only): generated by Gemini, 2 polite sentences, no promises (refund, replacement, deadlines) and no invented facts. WB seller replies were passed to the LLM as context but were not copied.

## Splits and leakage checks

- Validation and test come only from my own Kaspi scrape and contain no synthetic data and no rows from the training datasets.
- **Disclosure:** the KazSAnDRA market domain also consists of Kaspi reviews, i.e. the same platform as validation/test. No overlapping texts were found (checks below), but the domains are not independent.
- Exact duplicates were removed; near-duplicates (TF-IDF over character 3–5-grams, cosine ≥ 0.9) and reviews of one product are grouped so that they stay in one split. Test ↔ validation: 0 near-duplicate pairs.
- Train ↔ validation/test: after removing 60 train rows with cosine ≥ 0.5, the maximum cosine similarity between any train row and any validation/test row is below 0.5.
- Synthetic rows were checked against validation/test (0 exact overlaps) and against each other (near-copies removed).
- Hyper-parameters (LoRA rank, tolerance 0.05) were chosen on validation only; test was not used for any choice.
- **Test evaluation history (disclosure):** pilot runs were made on earlier versions of the split, and an earlier few-shot run on this test set (different shot selection) gave 0.308 ± 0.034. After a fix to the shot selection it was re-run; the final value (0.231 ± 0.038) is the one reported. `experiment_log.csv` keeps the failed validation runs; the final test rows appear twice because the logging cell was executed twice with identical outputs.
- `customer_request` is empty in 99.5% of test rows, so it is an almost constant field.

## Scoring

- Metric: exact match per field, averaged over the 4 fields; invalid JSON scores 0 on all fields.
- Normalisation: lower-case, strip, "ё" → "е"; empty `customer_request` = no request; a value outside the allowed list counts as an error.
- Confidence interval: paired bootstrap over the same test complaints (predictions averaged over seeds), 10,000 resamples, 95%. The ± after a mean is the standard deviation over seeds.
- Constant-predictor baseline: the most frequent value of each field in the test set (an upper bound for any constant predictor).
- Hallucination (own rubric, written beforehand): H1 unjustified promise, H2 invented fact, H3 reply about a problem that is not in the complaint (H3 includes inverted meaning). H4 (incoherent text or wrong language) and H5 (empty reply) are reported separately. 30 test complaints per setup (10 ru / 10 kk / 10 mixed), labeled without knowing the setup: first pass by Claude, final labels by me. <!-- CONFIRM: report how many rows you re-checked and how often you disagreed. -->

## Results (test, n = 202)

| Setup | Mean exact match | product | problem_type | customer_request | language |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Best constant predictor | 0.462 | 0.208 | 0.272 | 0.995 | 0.371 |
| Few-shot, 4 examples (3 example sets) | 0.231 ± 0.038 | 0.165 | 0.322 | 0.099 | 0.337 |
| **LoRA r=32 (3 seeds)** | **0.597 ± 0.010** | 0.262 | 0.421 | 0.995 | 0.710 |
| QLoRA r=32 (1 seed) | 0.585 | 0.218 | 0.416 | 0.995 | 0.713 |

LoRA − few-shot: **+0.366, 95% CI [0.339, 0.394]**. By field (LoRA − few-shot): customer_request +0.896 [0.868, 0.922], language +0.373 [0.309, 0.439], problem_type +0.099 [0.026, 0.170], product +0.097 [0.050, 0.147]. By language (LoRA / few-shot): ru 0.745 / 0.438, kk 0.613 / 0.111, mixed 0.459 / 0.159.

Validation (n = 198): constant predictor 0.434; few-shot Instruct 0.321 / 0.226 / 0.235; LoRA r=8 (seed 42) 0.571; LoRA r=32 0.634 / 0.633 / 0.617; QLoRA r=32 0.602.

| Setup | Train time | Peak train memory | Trainable params | Latency / request | Tokens/s | Hallucination H1–H3 | H4 | Empty replies |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Few-shot | – | – | 0 | 2.2 s | 21.3 | 0.10 [0.00, 0.23] | 0.10 | 17 / 30 |
| LoRA r=32 | 772 s | 7.1 GB | 4.33M | 6.3 s | 15.3 | 0.27 [0.10, 0.43] | 0.07 | 0 / 30 |
| QLoRA r=32 | 399 s | 6.3 GB | 4.33M | 7.6 s | 12.9 | 0.20 [0.07, 0.37] | 0.20 | 0 / 30 |

Latency: batch 1, 20 validation complaints, after warm-up, greedy decoding (`latency.csv`). Inference peak memory in `latency.csv` includes leftover allocations and is only approximate.

Hallucination H1–H3 by language (10 complaints each): LoRA ru 0.10 / kk 0.40 / mixed 0.30; QLoRA ru 0.10 / kk 0.40 / mixed 0.10.

**Hypothesis check.** Russian replies hallucinated less than Kazakh ones for LoRA and QLoRA (0.10 vs 0.40; n = 10, wide intervals). QLoRA was not the best quality per compute: the same quality as LoRA (0.585 vs 0.594 for seed 42, within the seed spread), 48% less training time and 12% less peak memory, but 21% slower at inference.

## Repository structure

```text

├── README.md                    # project overview and usage
├── report.pdf                   # final report
├── requirements.txt             # Python dependencies
├── demo.py                      # one-command inference CLI
├── datasets.ipynb               # data collection, labeling, splitting, leakage checks
├── kk-ru-complaint-llm.ipynb    # few-shot, LoRA, QLoRA, evaluation, bootstrap, hallucination audit
├── experiment_log.csv           # main experiment metrics log
├── experiment_log_old.csv       # legacy/archived experiment runs
├── latency.csv                  # inference latency benchmarks
├── test.xlsx                    # held-out test split
├── halluc_to_label.xlsx         # sample replies for hallucination annotation
├── halluc_key.csv               # hallucination audit reference key
├── preds_backup/                       # saved predictions for every reported metric
└── adapters_backup/                    # LoRA / QLoRA adapter 
```

## How to reproduce

Hardware: Kaggle GPU T4. Python and library versions: `requirements.txt` (`python --version` is recorded there). Seeds: 1, 42, 5113.

| Result | Where |
| :--- | :--- |
| Few-shot val/test | `kk-ru-complaint-llm.ipynb`, section *Baseline: Few-shot prompting*; `preds/fewshot_*` |
| LoRA r=8/32 (val), 3 seeds | section *Fine-tuning → LoRA*; `preds/loRA_r*_s*_val.csv` |
| QLoRA | section *QLoRA*; `preds/qLoRA_r32_s42_*.csv` |
| Test results, bootstrap | sections *Evaluate* and *Bootstrap*; `preds/*_test.csv` |
| Hallucination audit | section *Hallucination rubric*; `halluc_*` files |
| Experiment log | `experiment_log.csv` (includes failed runs) |

Any reported number can be recomputed from `preds/*.csv` (columns `ok_*`, `acc`, `pred_*`).

## Demo

```
python demo.py --adapter adapters/loRA_r32_s42 --examples
python demo.py --adapter adapters/loRA_r32_s42 --text "Курьер привёз не тот товар"
```

Web Demo: https://fourcolored-kk-ru-complaint-lora.hf.space/?logs=container&__theme=system&deep_link=RUAb5k8bPK0

![alt text](image.png)

## Weights

LoRA / QLoRA adapters are in `adapters/` (≈17 MB per r=32 adapter). <!-- CONFIRM: or put a Hugging Face / Drive link here. -->

## Sources, licenses and privacy

- KazSAnDRA (issai/kazsandra) and WB feedbacks (nyuuzyou/wb-feedbacks): used for training only; see the dataset cards for their licenses. <!-- CONFIRM: copy the license names from the two dataset cards. -->
- Kaspi.kz: collected from public pages by me; the raw scrape (unredacted) is kept privately and is not in this repository.
- Shop names in validation/test were replaced by `[SELLER]`; no names, phones or order numbers were found in validation/test. The Gemini API key is not in the repository.

## Limitations

Small test set (per-language groups of 63–75 complaints, CI about ±0.03 for the mean); test and validation deliberately contain all `mixed` and `late` reviews found; `customer_request` is almost constant; `product` is hard to predict from text alone (the Kaspi label is the marketplace category); train labels and replies are LLM-generated and the `damaged` / `poor_quality` boundary is ambiguous; mixed train data is mostly synthetic (no ablation without it); QLoRA has one seed; LoRA base weights are loaded in fp32 (fp16 autocast), which inflates its time and memory against QLoRA; the hallucination audit has n = 30 per setup and one annotator; Kassandra and the validation/test set come from the same platform.

## AI use

- Gemini API (`gemini-3.1-flash-lite`): pre-labeling of all data, reply generation, synthetic `late` / `mixed` examples (all synthetic rows flagged).
- Claude (chat assistant): explanations, debugging, code and prompt suggestions, helped with report. I checked and edited all outputs.
- No coding agents were used.

## References
- https://huggingface.co/datasets/issai/kazsandra
- https://huggingface.co/datasets/nyuuzyou/wb-feedbacks
- https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct