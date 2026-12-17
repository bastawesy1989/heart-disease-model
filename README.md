# 🫀 Heart disease model

A small machine learning project: predict significant coronary artery disease from a chest pain workup, then **evaluate it properly and look inside it**.

> 🧪 **Learning project, not for clinical use.** Built to understand how clinical prediction models are trained, evaluated and where they go wrong.

## The question

Given a patient's history, bloods, resting ECG and exercise test, do they have **significant coronary artery disease on angiography** (more than 50% narrowing in a major vessel), yes or no?

This is a **diagnostic** model (is disease there now?), not a prognostic risk score like QRISK.

## Data

| | |
| --- | --- |
| Source | [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease), Cleveland Clinic, late 1980s |
| Patients | 303, of whom 6 dropped for missing values → **297** |
| Features | 13: age, sex, chest pain type, resting BP, cholesterol, fasting glucose, resting ECG, max heart rate, exercise angina, ST depression, ST slope, vessels on fluoroscopy, thallium scan |
| Label | Angiography grade 0 → no disease; grades 1–4 → disease |
| Disease rate | 46% (a referral population, so high prevalence) |

## Method

1. Cleaned: dropped 6 patients with missing `ca` / `thal`; turned grades 0–4 into yes/no.
2. Split: **237 training / 60 test** patients, stratified, `random_state=42`.
3. Model: **logistic regression** with standard scaling, in one scikit-learn pipeline (so the test patients are scaled with training averages only).
4. Evaluated on the 60 held-out patients only.

Why logistic regression and not a neural network? Small, tabular data. A neural network would overfit, and logistic regression is explainable: you can read every weight.

## Results (60 test patients)

| Metric | Value |
| --- | --- |
| Accuracy (train / test) | 0.85 / 0.83 — small gap, no sign of overfitting |
| Sensitivity | **0.79** (missed 6 of 28 patients with disease) |
| Specificity | 0.88 |
| PPV | 0.85 |
| NPV | 0.82 |
| **AUC** | **0.95** |

|  | Predicted disease | Predicted no disease |
| --- | --- | --- |
| **Disease (28)** | 22 | 6 |
| **No disease (32)** | 4 | 28 |

- **Threshold:** at the default 50% threshold it misses about 1 in 5 patients with disease. The ROC curve shows a lower threshold could catch all 28 for about 7 false alarms. For a chest pain tool, that is probably the better trade-off: **choosing the threshold is a clinical decision, not a technical one.**
- **Calibration:** honest at the extremes (low and high risk), unreliable in the middle. With only 60 test patients, each middle group holds just a few patients.

## Looking inside the model

| Feature | Weight (scaled) | Clinical sense? |
| --- | --- | --- |
| `ca` vessels on fluoroscopy | +0.96 | ⚠️ Top feature, but it is close to imaging the answer itself: likely **leakage** |
| `thal` thallium defect | +0.74 | ✅ Ischaemia on imaging |
| `cp` chest pain type | +0.51 | ⚠️ Coded 1–4 as if it were a scale, but it is a category |
| `sex` (male) | +0.48 | ✅ |
| `oldpeak` ST depression | +0.44 | ✅ |
| `thalach` max heart rate | −0.21 | ✅ Good exercise capacity is reassuring |
| `age` | ~0 | ⚠️ Its effect is absorbed by correlated features (max HR, ST changes) |
| `fbs` high fasting glucose | **−0.33** | ❌ **Learned diabetes as protective**: clinically wrong |

**The main lesson:** the model scored an AUC of 0.95 and still learned things that are medically wrong. Weights show associations in this dataset, not causes. The likely reasons here are small numbers of diabetics, referral bias and correlated features. A black box would have hidden all of this, which is why a clinician needs to look inside a model, not just at its AUC.

## Limitations

- **Small:** 297 patients, 60 in the test set, so every metric has wide uncertainty.
- **Old and narrow:** one US referral clinic in the 1980s, mostly men. Expect worse performance in women, older patients and a UK population.
- **Internal validation only:** tested on patients from the same clinic it learned from. Results would almost certainly drop on **external validation**, as happened with the Epic Sepsis Model (AUC 0.63 at Michigan).
- **Possible leakage:** `ca` and `thal` come from imaging close to the angiogram itself, likely inflating the AUC.
- **High prevalence:** 46% disease. In a lower-prevalence setting such as primary care, PPV would fall.
- **Categorical features coded as numbers** (`cp`, `thal`, `slope`, `restecg`).

## Next steps

- Leakage test: retrain without `ca` and `thal` and compare the AUC.
- Check how uncertain the diabetes weight is (bootstrapping).
- One-hot encode the categorical features.
- Subgroup analysis: does it perform worse in women?

## Run it

Open [`heart_disease_model.ipynb`](heart_disease_model.ipynb) in Google Colab and run all cells. Built with Python, pandas 2.2.3, scikit-learn 1.6.1 and matplotlib.

Built with help from an AI coding assistant; every step was run, checked and understood by me.
