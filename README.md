# Prescription Parser: Clinical Named-Entity Recognition with a CRF

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Annakhani-DDS/prescription-parser-crf/blob/main/Prescription_Parser_CRF.ipynb)

A conditional random field (CRF) that reads a free-text medication instruction ("sig") and labels every word with its role, such as method, quantity, form, frequency or duration.

```
take 2 tabs every 6 hours x 10 days
Method · Qty · Form · EVERY · Period · PeriodUnit · FOR · Duration · DurationUnit
```

I built this as a dentist moving into clinical AI: prescriptions are short, abbreviated and full of shorthand (*bid*, *q4-6h*, *po*), which makes them a good small test of sequence labelling on clinical text.

## Results

| | Baseline features | Extended features |
|---|---|---|
| Token accuracy (80/20 split) | 0.870 | 0.870 |
| Macro F1 (80/20 split) | 0.666 | **0.720** |
| Macro F1 (5-fold cross-validation) | 0.708 | **0.759** |
| Weighted F1 (5-fold cross-validation) | 0.817 | **0.844** |
| Reference prescriptions matched (final model, all 56 sentences) | – | **18 / 19** |

- The extended features (words and POS tags two positions away, prefixes, hyphen and digit flags, number words) raised macro F1 by about 5 points.
- Cross-validation is used because the test split has only 12 sentences, so a single split is noisy.
- Error analysis showed that some labels failed only because words such as *orally* and *bid* happened to fall entirely in the test set.

## Method

1. 56 labelled prescriptions are split into tokens and tagged with NLTK part-of-speech tags.
2. Each word gets features from itself and its neighbours (lower-case form, suffix and prefix, digit flags, POS tag).
3. A CRF (`python-crfsuite`, L1 + L2 regularisation) learns which label sequences are likely.
4. The model is evaluated on held-out sentences, with 5-fold cross-validation, and against reference outputs.

## Limitations and safety

- 56 training sentences is far too few for real use; a real system needs thousands of labelled, de-identified prescriptions.
- There is no *Drug* label, so drug names are mislabelled (e.g. *Amoxcicillin*).
- A wrong dose or frequency label could harm a patient, so any real use would need a pharmacist to review every output, and patient data would need de-identification under PHIPA.

## Run it

Open it in Colab with the badge above, or run it locally:

```bash
pip install -r requirements.txt
jupyter notebook Prescription_Parser_CRF.ipynb
```

The notebook downloads the NLTK tagger it needs and runs in a few seconds.

---
Course project, AASD 4004 Machine Learning II, Applied A.I. Solutions Development, George Brown Polytechnic (Fall 2026). Author: Farideh (Anna) Khani, DDS.
