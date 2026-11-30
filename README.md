# Prescription Parser: Clinical Named-Entity Recognition with a CRF

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Annakhani-DDS/prescription-parser-crf/blob/main/Prescription_Parser_CRF.ipynb)

A conditional random field (CRF) that reads a free-text medication instruction ("sig") and labels every word with its role, such as drug, strength, method, quantity, form, frequency or duration.

```
amoxicillin 500mg po t.i.d. x ten days
→ amoxicillin/Drug 500/Strength mg/StrengthUnit po/PO tid/TID x/FOR 10/Duration days/DurationUnit

Amoxcicillin QID 30 tablets
→ amoxcicillin/Drug qid/QID 30/Qty tablets/Form
```

I built this as a dentist moving into clinical AI: prescriptions are short, abbreviated and full of shorthand (*bid*, *q4-6h*, *po*), which makes them a good small test of sequence labelling on clinical text.

## Results

### Before → after (the 56 original sigs, same 5-fold cross-validation)

| | Token accuracy | Macro F1 | Span (entity) F1 | Sigs fully correct |
|---|---|---|---|---|
| Original: extended features, 56 real sigs only | 0.872 | 0.759 | 0.872 | 0.571 |
| **Improved: + 1,000 synthetic sigs, normalisation, drug lexicon, tuned c1/c2** | **0.968** | **0.937** | **0.968** | **0.873** |

The test folds always contain only the original sigs; the synthetic sigs are added to the training folds only.

### Model trained only on synthetic data

| Test set | Token accuracy | Macro F1 | Span F1 | Sigs fully correct |
|---|---|---|---|---|
| Held-out synthetic sigs (41 drug names never seen in training) | 0.997 | 0.993 | 0.997 | 0.985 |
| All 56 original sigs (never used in training) | 0.973 | 0.960 | 0.973 | 0.893 |

### Original results (Parts 1–3, unchanged)

| | Baseline features | Extended features |
|---|---|---|
| Macro F1 (5-fold cross-validation) | 0.708 | 0.759 |
| Weighted F1 (5-fold cross-validation) | 0.817 | 0.844 |
| Reference prescriptions matched (final model) | – | 18 / 19 |

### What helped and what did not

- **More training data helped most.** Adding synthetic sigs raised macro F1 on the real sigs from 0.759 to 0.937.
- **New labels:** `Drug`, `Strength`, `StrengthUnit`, `Route` (non-oral routes) and `PRN`. Drug names are recognised even when misspelled (*Amoxcicillin*, *ibuprofin*).
- **No measurable gain** from the drug-lexicon and pattern features (span F1 on the real sigs 0.969 / 0.969 / 0.966). In the generated sigs the drug name always comes first, so the CRF finds it from its position.
- **Tuned c1/c2** (random search, 3-fold CV on synthetic data only): small gain on the real sigs (span F1 0.966 → 0.973).
- **One regression:** the final model matches **16 / 19** instructor reference sigs instead of 18 / 19. One failure is a gap in the generator (a sig that starts with a duration, *"5 days 2 tabs at bed"*); the other two are debatable reference labels.
- **Error analysis** on the real sigs: 7 wrong tokens out of 261. Three come from gaps in the generator; three come from inconsistent labels in the original data (for example, *"every day"* is labelled two different ways).

## Data: what is synthetic

- **Synthetic (not patient data):** 1,200 sigs made by a template generator in the notebook (1,000 for training, 200 for testing). They vary drugs, strengths, forms, routes, frequencies (*bid, tid, qid, q4–6h, prn, once daily*), durations, ranges (*2-4*, *two to four*), dotted abbreviations and typos.
- **Original:** the 56 labelled teaching sigs from the course, kept untouched as a test set.
- **Drug lexicon:** the generic names in *The Top 200 Drugs of 2024*, [ClinCalc DrugStats Database](https://clincalc.com/DrugStats/Top200Drugs.aspx) (data from the U.S. Medical Expenditure Panel Survey; CC BY-SA 4.0), with combination products split into ingredients (202 names).

**Caveat:** the generator copies the label conventions of the 56 original sigs, so the original sigs are not a fully independent test of real-world performance. The high synthetic scores reflect easy template text.

## Method

1. **Normalise** each sig: lower-case, strip punctuation, split `500mg` → `500 mg`, unify `b.i.d.` → `bid`, turn number words into digits.
2. Tag parts of speech with NLTK.
3. Build features for each word and its neighbours (±2 words and POS tags, prefixes and suffixes, digit / hyphen / shape flags, q-code pattern, drug-lexicon match including near spellings).
4. Train a CRF (`python-crfsuite`, L1 + L2 regularisation).
5. Score by token accuracy, macro F1 and entity-level (span) precision / recall / F1 with `seqeval`.

## Safety

- **A pharmacist or prescriber must review every output.** A wrong quantity, strength or frequency label could cause a dosing error.
- The synthetic data contains no patient information and does not reflect real prescribing patterns.
- Real prescriptions would need de-identification under Ontario's PHIPA and labelling by clinicians before any use.

## Run it

Open it in Colab with the badge above, or run it locally:

```bash
pip install -r requirements.txt
jupyter notebook Prescription_Parser_CRF.ipynb
```

The notebook downloads the NLTK tagger it needs and runs in about 3 minutes on a CPU. All random steps use fixed seeds.

---
Course project, AASD 4004 Machine Learning II, Applied A.I. Solutions Development, George Brown Polytechnic (Fall 2026). Author: Farideh (Anna) Khani, DDS.
