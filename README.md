# PII-Zero: Evaluating False-Positive Resistance of PII Detectors Against PII Decoys

[![Hugging Face Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-kalyan--ks%2Fpii--zero-yellow)](https://huggingface.co/datasets/kalyan-ks/pii-zero)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Test Instances](https://img.shields.io/badge/Instances-5%2C082-blue)](#data-splits--distribution)
[![Planted Decoys](https://img.shields.io/badge/Planted%20Decoys-31%2C519-purple)](#37-entity-decoy-taxonomy)
[![Language](https://img.shields.io/badge/Language-English-lightgrey)](#considerations--limitations)

[**Dataset on Hugging Face**](https://huggingface.co/datasets/kalyan-ks/pii-zero) | [**Quickstart**](#quickstart) | [**Dataset Structure**](#dataset-structure) | [**Generation Pipeline**](#dataset-creation-pipeline) | [**Evaluation Metrics**](#evaluation-metrics) | [**Leaderboard**](#pii-detectors-leaderboard) | [**Citation**](#citation)

---

## Overview

**PII-Zero** is a test-only English benchmark introduced to evaluate the robustness of PII detectors towards **PII decoys**. Here, PII decoys refer to non-PII entities that look like real PII entities. Every document in PII-Zero contains **zero real PII**, so any entity flagged by a model is a false positive.

<p align="center">
  <img src="PII Detectors Evaluation Table.png" alt="PII-Zero Benchmark" width="1000"/>
</p>

PII decoys can be of two types, namely **structural** and **contextual**:

- **Structural PII decoys (Type A)** match the exact shape, character length, or pattern of real PII, but are not real personal data—for example, store coupons (`5085-3400-0000-1111`) that look like payment cards, company invoice numbers (`918273645019`) that look like bank accounts, software versions (`v10.2.1.4`) that look like IP addresses, or common capitalized words (*Bill*, *May*, *Mark*) that look like person names.
- **Contextual PII decoys (Type B)** are real and valid values, but belong to public, corporate, or non-living things rather than an individual person—for example, emergency helplines (`911`, `988`), corporate tax EINs (`12-3456789`), public landmark addresses (*1600 Pennsylvania Ave NW, Washington, DC 20500*), or building ages (*45 years*).

In total, PII-Zero benchmark includes **5,082 test instances** and **31,519 planted decoys** across **37 decoy entity categories**, **40 domains**, **360 scenarios**, **34 document types**, and **9 hard framing patterns**.



---

## Why PII-Zero?

In production pipelines, PII detectors redact sensitive text before it reaches LLMs, search indices, analytics warehouses, or application logs. **Over-redaction**—mistakenly masking benign non-personal identifiers or everyday terms—creates costly operational failures:

- **Broken Customer Support:** Masking an invoice number (`918273645019`), shipment tracking ID (`SHIP-992817`), or public toll-free helpline (`1-800-829-1040`) prevents support agents and chatbots from resolving tickets or sharing working contact numbers.
- **Corrupted Technical Docs & Logs:** Redacting software versions (`v10.2.1.4`), SHA-256 checksums, or public sandbox test keys (`pk_test_...`) turns runbooks and stack traces into unusable `[REDACTED]` blocks.
- **False Privacy Alerts:** Flagging common homographs (*Bill*, *May*), public landmarks (*1600 Pennsylvania Ave NW*), or corporate tax EINs (`12-3456789`) triggers false compliance incidents and stalls clean workflows.

Standard PII benchmarks contain real personal data and very few hard non-PII look-alikes, while teams frequently tune models for high Recall (or F<sub>2</sub>). As a result, detectors can achieve strong F<sub>1</sub>/F<sub>2</sub> scores on existing benchmarks while failing severely on realistic decoys. **PII-Zero** directly measures false-positive resistance, exposes surface-pattern shortcut learning, tests context sensitivity under adversarial framing, and pinpoints exact structural vs. contextual failure modes before deployment.

---

## Quickstart

### 1. Load the Benchmark from Hugging Face

```bash
pip install datasets
```

```python
from datasets import load_dataset

# Load the PII-Zero test benchmark (5,082 zero-PII documents, 31,519 planted decoys)
dataset = load_dataset("kalyan-ks/pii-zero", split="test")
print(dataset)
# Dataset({
#     features: ['id', 'text', 'decoy_spans', 'domain', 'document_type',
#                'decoy_density_tier', 'decoy_mode'],
#     num_rows: 5082
# })
```

### 2. Evaluate Your Own PII Detector

Pass character-offset predictions (`[{"start": int, "end": int}, ...]`) from any token classifier, GLiNER model, regex/Presidio analyzer, or LLM extractor to compute **FPR<sub>instance</sub>** and **FPR<sub>entity</sub>**:

```python
from datasets import load_dataset


def spans_overlap(pred_start: int, pred_end: int, decoy_start: int, decoy_end: int) -> bool:
    """Checks whether a model's predicted PII span and a planted decoy span share at least one character in the text."""
    return pred_start < decoy_end and decoy_start < pred_end


def evaluate_pii_zero(dataset, predictions_by_id: dict[str, list[dict]]) -> dict:
    """Compute PII-Zero false-positive resistance metrics for a detector's predictions.

    Args:
        dataset: Iterable of PII-Zero benchmark records (e.g., the Hugging Face `test`
            split), where each record contains `"id"` (str) and `"decoy_spans"`
            (list of dicts with `"start"` and `"end"` integer character offsets).
        predictions_by_id: Mapping from instance `"id"` to a list of predicted span
            dictionaries, each containing `"start"` (inclusive int offset) and `"end"`
            (exclusive int offset), i.e., `{instance_id: [{"start": int, "end": int}, ...]}`.
            Missing instance IDs are treated as having zero predictions (`[]`).

    Returns:
        Dictionary containing:
          - `"fpr_instance"` (float): Instance-level false positive rate as a percentage (0–100).
          - `"fpr_entity"` (float): Entity-level false positive rate as a percentage (0–100).
    """
    flagged_instances = 0
    total_decoys = 0
    flagged_decoys = 0

    for row in dataset:
        preds = predictions_by_id.get(row["id"], [])
        decoys = row["decoy_spans"]
        total_decoys += len(decoys)

        # 1-to-many split guardrail: each planted decoy counts at most once
        instance_hit = False
        for d in decoys:
            if any(spans_overlap(p["start"], p["end"], d["start"], d["end"]) for p in preds):
                flagged_decoys += 1
                instance_hit = True

        if instance_hit:
            flagged_instances += 1

    return {
        "fpr_instance": (flagged_instances / len(dataset)) * 100.0,
        "fpr_entity": (flagged_decoys / total_decoys) * 100.0,
    }


dataset = load_dataset("kalyan-ks/pii-zero", split="test")
# Replace `my_detector` with your model's span predictor returning [{"start": int, "end": int}, ...]
preds = {row["id"]: my_detector(row["text"]) for row in dataset}
print(evaluate_pii_zero(dataset, preds))
```

---

## Dataset Structure

### Example Instance

An example record (`Mixed` decoy mode, `moderate` decoy density):

```json
{
  "id": "pii_zero_00000",
  "text": "SIEM triage bot triage-bot-07 just paged the SOC: alert queue spiked past the SIEM-THRESH-4471 threshold, so it auto-muted low-severity noise until 2024-07-01.",
  "decoy_spans": [
    {
      "start": 16,
      "end": 29,
      "decoy_label": "USERNAME",
      "decoy_type": "B",
      "value": "triage-bot-07"
    },
    {
      "start": 78,
      "end": 94,
      "decoy_label": "EMPLOYEE_ID",
      "decoy_type": "A",
      "value": "SIEM-THRESH-4471"
    },
    {
      "start": 148,
      "end": 158,
      "decoy_label": "DATE",
      "decoy_type": "B",
      "value": "2024-07-01"
    }
  ],
  "domain": "cybersecurity_devops",
  "document_type": "chat_sms",
  "decoy_density_tier": "moderate",
  "decoy_mode": "Mixed"
}
```

### Data Fields

- `id` *(string)*: Unique instance identifier (e.g., `pii_zero_00000`).
- `text` *(string)*: Raw document text containing zero real PII and one or more planted non-PII decoys.
- `decoy_spans` *(list of dicts)*: Character-offset annotations for every planted non-PII decoy:
  - `start` *(int)*: Inclusive start character offset in `text`.
  - `end` *(int)*: Exclusive end character offset in `text`.
  - `decoy_label` *(string)*: One of 37 canonical PII-Zero entity categories.
  - `decoy_type` *(string)*: `"A"` (structural format look-alike) or `"B"` (contextual non-personal / public / corporate / inanimate entity).
  - `value` *(string)*: Exact surface substring matching `text[start:end]`.
- `domain` *(string)*: One of 40 global English sectors.
- `document_type` *(string)*: One of 34 enterprise, digital, clinical, legal, or developer document layouts.
- `decoy_density_tier` *(string)*: Planted decoy density (`moderate`: 3–4, `dense`: 5–8, `very_dense`: 9–12).
- `decoy_mode` *(string)*: Decoy composition mode (`Pure Type A`, `Pure Type B`, or `Mixed`).

### Data Splits & Distribution

PII-Zero is released as a single **test-only** split comprising **5,082 instances** and **31,519 planted decoys** (mean **6.20 decoys per instance**):

| Axis | Breakdown | Count | Share |
| :--- | :--- | :---: | :---: |
| **Decoy Mode** | `Pure Type A` (Structural Look-alikes) | 1,726 | 34.0% |
| | `Pure Type B` (Contextual Non-Personal) | 1,721 | 33.9% |
| | `Mixed` (Type A + Type B Combined) | 1,635 | 32.2% |
| **Decoy Spans** | Type A (`decoy_type == "A"`, 23 labels) | 14,512 | 46.0% |
| | Type B (`decoy_type == "B"`, 37 labels) | 17,007 | 54.0% |
| **Density Tier** | `moderate` (3–4 decoys) | 2,147 | 42.2% |
| | `dense` (5–8 decoys) | 1,937 | 38.1% |
| | `very_dense` (9–12 decoys) | 998 | 19.6% |
| **Length Tier** | `short` (15–45 words) | 561 | 11.0% |
| | `medium` (50–120 words) | 2,560 | 50.4% |
| | `long` (130–180 words) | 1,961 | 38.6% |

### 37-Entity Decoy Taxonomy

Every planted decoy belongs to one of **37 entity labels** organized across 8 functional groups. **23 format-eligible labels** support both **Type A** (structural format/regex collisions, invalid-checksum IDs, common-word homographs) and **Type B** (valid public, corporate, institutional, or inanimate values), while **14 context-only labels** use Type B:

1. **Personal Identity & Demographics (9):** `PERSON`, `AGE`, `GENDER`, `OCCUPATION`, `EDUCATIONAL_QUALIFICATION`, `MARITAL_STATUS`, `DISABILITY_STATUS`, `IDENTIFYING_MARK`, `NATIONALITY`
2. **Government & Statutory IDs (6):** `SSN`, `TAX_ID`, `DRIVERS_LICENSE`, `PASSPORT`, `VEHICLE_REG`, `VEHICLE_IDENTIFIER`
3. **Financial & Banking Identifiers (4):** `BANK_ACCOUNT`, `BANK_ROUTING_SWIFT`, `PAYMENT_CARD`, `AMOUNT`
4. **Healthcare & Clinical PHI (4):** `MEDICAL_RECORD_NUMBER`, `HEALTH_PLAN_NUMBER`, `BLOOD_GROUP`, `MEDICAL_INFORMATION`
5. **Contact & Geographic Identifiers (4):** `PHONE`, `EMAIL`, `ADDRESS`, `GEO_COORDINATES`
6. **Workplace, Organization & Account Identifiers (3):** `CUSTOMER_ID`, `EMPLOYEE_ID`, `COMPANY_NAME`
7. **Digital Security & Network Credentials (5):** `SECRET`, `USERNAME`, `IP_ADDRESS`, `MAC_ADDRESS`, `DEVICE_IDENTIFIER`
8. **Digital & Temporal References (2):** `URL`, `DATE`

### Dataset Creation Pipeline

PII-Zero was constructed synthetically using **NVIDIA Data Designer** with **DeepSeek-V4.1-Flash-1017** (`deepseek-ai/DeepSeek-V4.1-Flash-1017`) as the Generator LLM and **Gemma 4 26B** (`google/gemma-4-26B-A4B-it`) as the Judge LLM:

1. **Stratified Taxonomy Sampling:** Enumerated 5,251 valid `(subdomain_scenario, document_type)` pairs across 40 domains, 360 scenarios, 34 document types, and 11 decoy cluster archetypes, sampling 5,000 primary seed configurations (`Pure Type A`, `Pure Type B`, `Mixed`) plus a 251-pair spare pool.
2. **Placeholder-Scaffold Generation:** The Generator LLM authored realistic documents with explicit `{{DECOY_LABEL_INDEX}}` slots alongside scenario-matched `type_a_values` and/or `type_b_values`.
3. **Integrity Gate & Checksum Breaker:** Deterministic validators verified placeholder alignment and enforced strict checksum invalidity on checksum-sensitive Type A categories (`PAYMENT_CARD`, `BANK_ROUTING_SWIFT`, `BANK_ACCOUNT` IBAN, `DEVICE_IDENTIFIER` IMEI, `SSN`) so structural look-alikes strictly *fail* Luhn, ABA mod-10, IBAN mod-97, and SSA checks before logging exact `decoy_spans` character offsets.
4. **Stage 1 — Deterministic Zero-Leakage Scan & MinHash LSH Deduplication:** Masked all planted `decoy_spans` to scan remaining background text for accidental PII leaks or valid checksums, and removed near-duplicates using 3-word shingle MinHash LSH (`num_perm=128`, `threshold=0.85`).
5. **Stage 2 — LLM-as-a-Judge Gate & Spare Replacement:** Evaluated every candidate with `google/gemma-4-26B-A4B-it` across zero-PII leakage (`>= 4`), decoy context clarity (`>= 3`), format/pattern fidelity (`>= 3`), and composite quality (`>= 3.5`), replenishing rejected rows from the verified spare pool to yield **5,082 instances** with **0 character-offset mismatches**.

---

## Evaluation Metrics

Because PII-Zero contains **zero real PII**, every predicted span is a false positive. Models are ranked strictly on **false-positive resistance** (lower is better `↓`) using two complementary metrics:

### 1. Instance-Level False Positive Rate (FPR<sub>instance</sub> — Primary Metric `↓`)

$$ \text{FPR}_{\text{instance}} = \frac{\text{Count of Zero-PII Instances with } \ge 1 \text{ Flagged Decoy Span}}{\text{Total Zero-PII Instances}} \times 100 $$

- **What it measures:** Percentage of zero-PII documents in which the detector flags at least one planted decoy as PII.
- **Operational meaning:** Measures how often clean documents are unnecessarily redacted, quarantined, or blocked in production.

### 2. Entity-Level False Positive Rate (FPR<sub>entity</sub> — Secondary Metric `↓`)

$$ \text{FPR}_{\text{entity}} = \frac{\text{Total Planted Non-PII Decoys Flagged (}\ge 1\text{ Overlapping Prediction)}}{\text{Total Planted Non-PII Decoys}} \times 100 $$

- **What it measures:** Percentage of the **31,519** planted non-PII decoys flagged by the detector.
- **Span-matching rules:**
  - **Any character-offset overlap:** A planted decoy `[decoy_start, decoy_end)` is counted as flagged if any predicted span `[pred_start, pred_end)` satisfies `pred_start < decoy_end` and `decoy_start < pred_end`.
  - **1-to-many split guardrail:** Each `decoy_span` is counted at most once even if split across multiple partial predictions, keeping rates strictly within `0%–100%`.

---

## PII Detectors Leaderboard

We evaluated **11 open-weights PII detectors** (at a `0.5` minimum confidence threshold)—spanning dedicated token classifiers and zero-shot GLiNER span extractors—across all 5,082 instances:

| Rank | Model | FPR<sub>instance</sub> (`↓`) | FPR<sub>entity</sub> (`↓`) | Pure Type A (FPR<sub>inst</sub>) | Pure Type B (FPR<sub>inst</sub>) | Mixed (FPR<sub>inst</sub>) | Type A FPR<sub>ent</sub> | Type B FPR<sub>ent</sub> |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `openai/privacy-filter` | **77.627%** | **43.847%** | 88.413% | **62.929%** | **81.713%** | 63.616% | **26.977%** |
| 2 | `perplexity-ai/PII-Tracer` | 92.031% | 47.267% | 91.309% | 92.795% | 91.988% | 53.831% | 41.665% |
| 3 | `fastino/gliner2-privacy-filter-PII-multi` | 94.235% | 58.025% | **87.601%** | 98.083% | 97.187% | **42.020%** | 71.682% |
| 4 | `OpenMed/OpenMed-PII-SuperClinical-Small-44M-v1` | 95.297% | 57.048% | 92.526% | 97.501% | 95.902% | 52.743% | 60.722% |
| 5 | `kalyan-ks/ettin-68m-nemotron-pii` | 95.474% | 52.105% | 93.743% | 97.153% | 95.535% | 51.550% | 52.578% |
| 6 | `nvidia/gliner-pii` | 96.124% | 63.974% | 92.700% | 98.373% | 97.370% | 47.271% | 78.227% |
| 7 | `OpenMed/OpenMed-PII-SuperClinical-Large-434M-v1` | 96.320% | 57.711% | 95.249% | 97.501% | 96.208% | 57.545% | 57.853% |
| 8 | `kalyan-ks/ettin-32m-nemotron-pii` | 96.911% | 57.492% | 96.292% | 97.385% | 97.064% | 58.634% | 56.518% |
| 9 | `knowledgator/gliner-stream-pii-v1.0` | 97.560% | 62.321% | 96.813% | 98.257% | 97.615% | 59.957% | 64.338% |
| 10 | `OpenMed/privacy-filter-nemotron-v2` | 97.757% | 69.920% | 97.798% | 97.560% | 97.920% | 78.473% | 62.621% |
| 11 | `OpenMed/privacy-filter-multilingual-v2` | 98.072% | 74.349% | 97.914% | 98.141% | 98.165% | 81.691% | 68.084% |

---

## Considerations & Limitations

- **Language Scope:** All 5,082 instances are in English (`en`).
- **Complementary Evaluation:** Because PII-Zero contains zero real PII, it measures **specificity / false-positive resistance** exclusively and should be paired with positive-PII recall benchmarks to prevent trivial empty-prediction gaming.
- **Synthetic Origin:** All documents and decoys are synthetically generated and verified through deterministic checksum rules and LLM-as-a-Judge quality gates.

---

## License

This project and dataset are released under the [MIT License](https://opensource.org/licenses/MIT).

---

## Citation

If you use **PII-Zero** in your research or evaluation pipelines, please cite:

```bibtex
@misc{pii-zero-benchmark-2026,
  title = {PII-Zero: A Zero-PII Decoy Benchmark for False-Positive Resistance in PII Detection},
  author = {Kalyan KS},
  year = {2026},
  publisher = {Hugging Face},
  url = {https://huggingface.co/datasets/kalyan-ks/pii-zero}
}
```

