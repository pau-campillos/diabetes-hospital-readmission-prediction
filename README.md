# Predicting early hospital readmission in diabetic patients

🇬🇧 English · [🇪🇸 Español](README.es.md)

Machine learning project that predicts whether a diabetic patient will be **readmitted to hospital within 30 days** of discharge, using the public *Diabetes 130-US Hospitals (1999–2008)* dataset. It compares Naïve Bayes, K-NN, Decision Trees, SVM, tree ensembles and a neural network under one common validation protocol.

Made for the **Data Mining** course (Computer Engineering degree, EPSEVG – Universitat Politècnica de Catalunya, UPC) by Pau Campillos and Lidia Gil.

## Problem

- **Task:** binary classification. Class 1 = readmitted in <30 days, class 0 = not readmitted or readmitted after 30 days.
- **Data:** 101,766 hospital admissions and 50 columns. After cleaning: 69,987 unique patients and 100 features.
- **Main difficulty:** strong class imbalance (only **8.98%** of patients are class 1) and heavily overlapping classes.
- **Main metric:** F1-score of class 1. Accuracy is misleading here: a model that always predicts "no readmission" gets 91% accuracy and detects nothing. A model that always predicts class 1 has F1 = 0.165, so that is the baseline to beat.

## Method

1. **Exploratory analysis:** distributions, outliers, correlations, missing values (`?` and the literal `None` in lab-test columns, which means "test not done" and is kept as a category).
2. **Preprocessing:** keep only the first visit of each patient (avoids leakage between train and validation), remove deaths and hospice discharges, drop columns that are almost empty or constant, group age and ICD-9 diagnosis codes, one-hot encoding.
3. **Validation protocol:** stratified 80/20 train/validation split, and 5-fold stratified cross-validation on train for every tuning decision. The scaler is fitted on train only. Seed `42` everywhere.
4. **Models:** Gaussian and Bernoulli Naïve Bayes, K-NN, Decision Tree, SVM (linear, polynomial, RBF, ensemble of 5 RBF), Bagging, Random Forest, AdaBoost, XGBoost, hard and soft Voting, and an MLP in PyTorch. Class imbalance is handled with class weights.
5. **Comparison:** 95% confidence intervals for accuracy and McNemar's test between the three best models.

Extensions beyond the assignment are marked **[EXTRA]** in the notebook and report: BernoulliNB, XGBoost and the PyTorch MLP.

## Results

Evaluated on the hold-out validation set (13,998 patients, 1,257 positives):

| Model | F1 (class 1) | Precision | Recall | Accuracy |
|---|---|---|---|---|
| Random Forest | **0.2143** | 0.1375 | 0.4861 | 0.6800 |
| XGBoost [EXTRA] | 0.2113 | 0.1293 | 0.5776 | 0.6129 |
| Majority Voting (hard) | 0.2111 | 0.1296 | 0.5688 | 0.6182 |
| MLP PyTorch [EXTRA] | 0.2104 | 0.1273 | 0.6062 | 0.5913 |
| Bagging | 0.2101 | 0.1375 | 0.4447 | 0.6997 |
| Decision Tree (depth 4) | 0.2098 | 0.1273 | 0.5951 | 0.5974 |
| Linear SVM | 0.2086 | 0.1285 | 0.5537 | 0.6228 |
| *Trivial baseline (always class 1)* | *0.165* | *0.0898* | *1.0* | *0.0898* |

**Main findings**

- Very different models end up in the same narrow F1 band (0.20–0.21). The limit seems to come from the information in the data, not from the algorithms: factors such as adherence to treatment or family support are not in the dataset.
- The most important variables are the discharge destination, previous admissions in the last year, number of lab procedures, number of medications and length of stay.
- A Decision Tree with 11 leaves is useful to group patients by risk (up to 3.6× the average readmission rate), even if it cannot predict a single patient with certainty.
- We recommend Random Forest as the main model. XGBoost or Voting are better if the priority is to detect more readmissions, at the cost of more false alarms.

The full discussion, tables and limitations are in the [report](docs/report_en.docx) (also in [Catalan](docs/report_ca.docx)) and the [presentation](docs/presentation_ca.pptx) (Catalan).

## Figures

![Global model comparison](docs/figures/00_global_model_comparison.png)

| Random Forest: top 15 variables | Ensembles: F1 vs. number of estimators |
|---|---|
| ![Random Forest variable importance](docs/figures/15_random_forest_top15_importance.png) | ![Ensembles F1 vs n_estimators](docs/figures/16_ensembles_f1_vs_n_estimators.png) |

![Optimal Decision Tree (depth 4, 11 leaves)](docs/figures/10_decision_tree_optimal.png)

All the figures of the analysis are in [`docs/figures/`](docs/figures/). They come from the executed notebook, so their labels are in Catalan (except the global comparison, which is built from the final table of the notebook).

## Repository structure

```
.
├── notebooks/
│   └── diabetes_code_readmission_analysis.ipynb   # full analysis, with outputs
├── src/
│   └── diabetes_readmission_analysis.py           # same code exported as a script
├── data/
│   └── README.md                                  # where to download the dataset
├── docs/
│   ├── report_en.docx                             # project report (English)
│   ├── report_ca.docx                             # project report (Catalan, original)
│   ├── presentation_ca.pptx                       # slides (Catalan)
│   └── figures/                                   # all figures of the analysis
├── results/                                       # generated files (clean CSV, figures)
├── requirements.txt
├── LICENSE
├── README.md
└── README.es.md
```

## How to run

You need Python 3.10 or newer.

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/diabetes-readmission-prediction.git
cd diabetes-readmission-prediction

# 2. Create a virtual environment and install the dependencies
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Download the dataset (see data/README.md) and save it as data/diabetic_data.csv

# 4. Run the notebook from the notebooks/ folder
cd notebooks
jupyter notebook diabetes_code_readmission_analysis.ipynb
```

To run it as a script instead: `cd src && python diabetes_readmission_analysis.py`.

**Notes**

- Run all cells from top to bottom: later blocks reuse variables from earlier ones.
- Some searches are slow (for example, the RBF SVM grid took about 9 minutes in our run). No GPU is needed.
- Code comments and printed messages are in Catalan.
- Results can vary slightly across library versions and machines.

## Data and references

- Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999-2008* [Dataset]. UCI Machine Learning Repository.
- Strack, B. et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records*. BioMed Research International, 2014, 781670.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. JMLR 12, 2825–2830.
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD '16.
- Paszke, A. et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 32.

## Disclaimer

This is an academic project. The models are **not** validated for clinical use.

## License

The code is released under the [MIT License](LICENSE). The dataset belongs to its authors and is subject to the licence on the UCI page.
