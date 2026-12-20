# Estudante 
Gilberto Antero Botas Júnior - 20260523

# Baseline Predictive Pipeline -- ETAI

This is the **starting point** for your semester project: a small but *complete* predictive pipeline -- every piece a real project needs (entry point, config, data loading, preprocessing, model, evaluation), just kept as simple as possible for now.

The task: predict two-year recidivism using ProPublica's COMPAS
dataset -- the data behind a real 2016 investigation into a risk-
assessment algorithm actually used by US courts to help inform bail and sentencing decisions. See `data/README.md` for the full problem description and a complete data dictionary before you start.

It has some **deliberately weak spots**. Part of your work this
semester is finding them and making them better -- see the pipeline progress table below, which tracks what changes and why as the weeks
go on.

## Project structure

```
.
├── main.py                # entry point: run the whole pipeline
├── config.yaml             # all tunable settings live here
├── requirements.txt
├── src/
│   ├── data.py             # loading
│   ├── preprocessing.py    # cleaning + development/test split
│   ├── model.py             # model and full pipeline construction
│   ├── evaluate.py         # default-model CV + final evaluation
│   ├── tuning.py           # Optuna search + nested CV
│   └── results.py          # saves each run's report to disk
├── results/                # runs.csv scoreboard; old text reports remain ignored
└── data/
    ├── compas_two_year_recidivism.csv
    └── README.md            # problem description + full data dictionary
```

## Pipeline progress

This table is updated after each practical class, so you can always see what changed in the pipeline and why -- it's a running log, not a fixed syllabus.

| Week | Practical class focus | Added to the pipeline |
|------|------------------------|------------------------|
| 2 | Introduction & baseline pipeline | Initial version: project structure, a single naive train/test split (no cross-validation), minimal preprocessing (drop rows with missing values, one-hot encode categoricals), logistic regression baseline, a first (deliberately simple) fairness check comparing our model's and COMPAS's own false-positive rate by race, train-vs-test accuracy reporting (to start spotting overfitting), and each run's full report saved automatically to `results/` |
| 3 | Data diagnosis and preprocessing | Clean invalid values and categories; impute, encode, and scale features within the model pipeline. |
| 4 | Cross-validation and model comparison | Compare four complete preprocessing-and-model pipelines on the same five stratified folds of the development set. Select by mean validation accuracy, refit on all development rows, then report the held-out test result. |
| 5 | Hyperparameter tuning | Search model settings with Optuna inside three-fold CV, and compare each tuning procedure with five outer folds. Refit the selected settings on all development rows. |
| 6 | Ensembles and feature challenges | Add an oblique forest and AdaBoost, tune the ensemble candidates, then check three fixed-formula features and AdaBoost with a logistic base learner. |
| 7 | Boosting, probability metrics and scoreboard | Add gradient boosting, histogram gradient boosting and Naive Bayes; compare models by nested ROC-AUC, choose a decision threshold on development predictions, and save candidate runs in one CSV. |
| 8 | XGBoost and feature selection | Add XGBoost and a voting selector inside the cross-validated pipeline; tune selection with the model and compare selected versus full features on paired outer folds. |
| 9 | Beyond COMPAS | Run Adult income through a separate config, audit model false-positive rates by sex, and export predictions for the 2,000 unlabeled people. |
| 10 | Missing values and deployment | Compare numeric imputers on paired folds; save the fitted pipeline and chosen threshold; predict new CSV rows from the terminal. |
| 11 | Outliers and anomaly scores | Explore Isolation Forest, LOF and DBSCAN; add an optional anomaly-score feature inside cross-validation and compare its effect on prediction. |

## Environment setup

You only need to do this once per machine.

### macOS / Linux
```bash
python3 -m venv venv                 # creates an isolated Python environment in a folder called "venv"
source venv/bin/activate             # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```

### Windows -- PowerShell
```powershell
python -m venv venv                  # creates an isolated Python environment in a folder called "venv"
venv\Scripts\activate                # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```
If PowerShell blocks the activation script, run this once first:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Windows -- cmd.exe
Same three steps as above, just with cmd's own activation command:
```cmd
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

Once the environment is active you'll see `(venv)` at the start of your prompt. To leave it later, run `deactivate` (same command on every OS).

### Every time after the first

Creating the environment and installing packages only needs to happen once, ever. Every other time you sit down to work -- a new terminal window, the next practical class, tomorrow -- you don't repeat any of the steps above. From the project's root folder, you just need to:

**macOS / Linux**
```bash
source venv/bin/activate
python main.py
```

**Windows**
```powershell
venv\Scripts\activate
python main.py
```

That's it -- activate, then run. If you don't see `(venv)` at the start of your prompt, the environment isn't active and `python main.py` may use the wrong Python (or fail to find a package) entirely.

## Running the pipeline

With the environment active (see above), from the project's root
folder, on any OS:
```bash
python main.py
```

This loads `config.yaml`, cleans the data, separates the test rows, and prints:
- the default and tuned nested-CV scores for every configured model, using ROC-AUC to choose one
- the decision threshold chosen from development-set out-of-fold probabilities
- all eight metrics on the test split for the selected model only

Each model adds a row to `results/runs.csv`. The CSV contains the eight metric summaries, selection-metric scores for each fold, tuned settings, the dummy baseline, a paired comparison with the selected model, and the confusion and fairness data. The selected row also includes its optimized threshold and test metrics. This replaces new timestamped text reports; old text files remain as historical runs.

Keep the `test_set` seed fixed and choose models and thresholds from development data. To change the search budget, edit `tuning.n_trials` in `config.yaml`. Set `tuning.enabled: false` to run the candidate models without hyperparameter search.

You're free to improve on this structure or restructure it entirely -- what matters is that your project stays runnable end-to-end with a single command, and that each piece (data, preprocessing, model, evaluation) stays easy to find and change independently.

## Dataset

See `data/README.md`.

# Week 2 - Result Progress
After running the code for the first time, the logistic regression model is a better model for this dataset, because although the train accuracy (67,9%) is lower than the decision tree model (82,9%), the test accuracy is bigger and the gap between the train and test accuracies is smaller, becoming less prone to overfitting.

# Week 3 - Data Cleaning Results
After running the code with data cleaning implemented in the pipeline, the logistic regression model gap between the train accuracy and test accuracy increases from +0.001 to +0.019 (train accuracy of .679 to .676 and test from .678 to .657), and for the decision tree, the gap went from +0.197 to +0.181 (train accuracy of 0.829 to 0.792 and test from 0.632 to 0.611). Overall the logistic regression model is still between because the test accuracy is higher and the gap is smaller than the decision tree model, making it's generalization factor still better.

# Week 4 - Data Processing Results
After running the code on the 4 models (dummy, decision tree, logistic regression and random_forest), logistic regression is still the best model to pick out of all of them. With imputation, Encoding and Robust Scaling applied, the model achieved the highest test accuracy of 65,7%, on validation with a gap of +0.018.

# Cross-Validation Results

The development set is evaluated with the same five stratified folds for every model. Preprocessing is inside the pipeline, so each fold learns its imputation, encoding, and scaling only from that fold's training rows. The model with the highest mean validation accuracy is refit on all development rows before one held-out test evaluation.

| Model | CV accuracy (mean ± sample SD) | Mean train–validation gap |
|---|---:|---:|
| Dummy | 0.549 ± 0.000 | 0.000 |
| Logistic regression | **0.673 ± 0.014** | 0.002 |
| Decision tree | 0.625 ± 0.017 | 0.176 |
| Random forest | 0.631 ± 0.016 | 0.170 |

Logistic regression has the best mean validation accuracy and a small train–validation gap. The selected model scored 0.657 on the held-out test set. The tree models have much larger gaps, suggesting overfitting. These numbers use accuracy, so the classification report and false-positive rates should also be considered when judging practical performance.

**Methodological note:** Earlier weeks already inspected the same test split and used repeated splits to select preprocessing. This test result is useful for the class comparison, but it is not a fully untouched final estimate. Future choices should be made from development-set cross-validation only; a genuinely new external dataset would be needed for a fresh final estimate.

# Week 5 - Hyperparameter Tuning Results

This week I wanted to find out whether the trees did badly in Week 4 because of the algorithms themselves or because I had left their settings at the defaults. I used Optuna to try different settings for the decision tree, random forest and logistic regression. I left the dummy classifier as a baseline.

For each model, the inner three folds chose the settings and the outer five folds measured how well that tuning process worked on unseen rows. I compared models using the outer scores. The best Optuna trial is useful for choosing settings, but its score is likely to look a little too good after trying many options.

| Model | Default CV mean ± SD | Tuned nested CV mean ± SD | Mean train–validation gap | Trials |
|---|---:|---:|---:|---:|
| Dummy | 0.549 ± 0.000 | 0.549 ± 0.000 | 0.000 | 0 |
| Logistic regression | 0.673 ± 0.014 | 0.672 ± 0.016 | 0.004 | 20 |
| Decision tree | 0.625 ± 0.017 | 0.674 ± 0.010 | 0.011 | 30 |
| Random forest | 0.631 ± 0.016 | **0.681 ± 0.014** | 0.008 | 15 |

The two tree models improved quite a lot after tuning. The decision tree went from 0.625 to 0.674, and the random forest from 0.631 to 0.681. Logistic regression barely changed. The random forest came first, although the difference from the other two models is small compared with how much the scores vary between folds. I would call it the best model in this run, but not a clear winner in general.

The final search chose a random forest with `n_estimators=50`, `max_depth=12`, `min_samples_leaf=46` and `max_features=0.5`. After training it on all the development rows, I got 0.673 accuracy on the test split. We had already looked at this same test split in earlier practicals, so I would use the nested-CV scores for the comparison rather than treat the test score as a completely fresh estimate. The full fold scores and reports are in `results/`.

# Week 6 - Ensembles and Challenges

This week I added AdaBoost and a simple oblique forest. The oblique forest is the notebook's scikit-learn construction: each bagged tree sees its own sparse random projection of the features. It is not the `treeple` implementation of SPORF. Both models still go through the same preprocessing pipeline and cross-validation as the earlier models.

I ran six Optuna trials per tuned model, with three inner and five outer folds. This smaller budget kept the run manageable tonight; the settings may change with a wider search. Every model used the same outer folds and the same three engineered features listed below.

| Model | Default CV mean ± SD (gap) | Tuned nested CV mean ± SD (gap) | Best trial's inner score | Final chosen settings |
|---|---:|---:|---:|---|
| Dummy | 0.549 ± 0.000 (0.000) | 0.549 ± 0.000 (0.000) | — | None |
| Logistic regression | 0.675 ± 0.010 (0.001) | 0.675 ± 0.012 (0.001) | 0.676 | `C=0.0177` |
| Decision tree | 0.630 ± 0.015 (0.172) | 0.673 ± 0.006 (0.010) | 0.675 | depth 4, leaf 1, entropy |
| Random forest | 0.632 ± 0.015 (0.171) | 0.676 ± 0.010 (0.019) | 0.677 | 100 trees, depth 4, leaf 2, `max_features=sqrt` |
| Oblique random forest | 0.641 ± 0.010 (0.161) | **0.677 ± 0.013 (0.010)** | 0.678 | 50 trees, 8 projected features, depth 9, leaf 77 |
| AdaBoost | 0.671 ± 0.009 (0.007) | 0.673 ± 0.008 (0.015) | 0.675 | depth 2, 94 rounds, learning rate 0.391 |

The oblique forest ranks first by mean outer-fold accuracy, so it is the model selected by the pipeline. Its lead over the ordinary forest is only 0.001, far smaller than either model's fold-to-fold standard deviation. I would report **0.677 ± 0.013 nested-CV accuracy** as the estimate for this tuned oblique-forest procedure, while saying plainly that these models are too close to call a clear overall winner. The selected forest got 0.674 on the reused test split. The chosen tree settings make sense on this dataset: both forests restrict tree size rather than leaving every tree fully grown. The full fold scores and classification and fairness reports are in `results/`.

## Challenge 1: fixed-formula features

I added `priors_per_adult_year` from the notebook, plus `juvenile_offense_total` (the sum of the three juvenile counts) and `age_priors_interaction` (age multiplied by prior count). These formulas use values from each row only. They do not need a mean, category frequency, or any other statistic learned from the dataset, so I can calculate them before the split. Missing inputs remain missing and are imputed inside each training fold.

For a quick challenge check, I compared each model with and without these columns using the same three outer folds, two inner folds and four Optuna trials. These are smaller runs than the main comparison, so I treat the differences as exploratory.

| Model | Without features | With features | Difference |
|---|---:|---:|---:|
| Logistic regression | 0.672 ± 0.010 | 0.675 ± 0.007 | +0.003 |
| Random forest | 0.679 ± 0.011 | 0.676 ± 0.002 | -0.003 |
| AdaBoost | 0.680 ± 0.014 | 0.674 ± 0.005 | -0.006 |

Logistic regression gained a little. The ensembles did not, and none of the differences is larger than the fold-to-fold variation. The three extra features stay in the pipeline as an experiment, but this run does not give me a strong reason to expect them to improve an ensemble.

## Challenge 2: boosting logistic regression

On the same three development folds, ordinary logistic regression scored 0.674 ± 0.005 and AdaBoost with logistic regression as its base learner scored 0.673 ± 0.010. Boosting did not help here. A weighted sum of linear *scores* would still be linear; AdaBoost combines the base classifiers' hard votes, so its boundary need not be one straight line. In this dataset, that extra flexibility did not improve accuracy in this small check.

# Week 7 - More Models and Evaluation Metrics

This week I tried three more models: gradient boosting, histogram gradient boosting and Naive Bayes. I also changed the comparison from accuracy alone to several metrics, including precision, recall and ROC-AUC. I used ROC-AUC to choose the model and balanced accuracy to choose its prediction threshold. Where a model supports class weights, I set them to `balanced`. The results for all nine models are now together in `results/runs.csv`, which makes it easier to compare the runs.

I tried six hyperparameter settings per model. These were the ROC-AUC scores from nested cross-validation:

| Model | Mean ROC-AUC ± fold SD |
| --- | ---: |
| Histogram gradient boosting | **0.727 ± 0.013** |
| Oblique random forest | 0.727 ± 0.012 |
| Gradient boosting | 0.726 ± 0.011 |
| Random forest | 0.725 ± 0.012 |
| AdaBoost | 0.725 ± 0.014 |
| Logistic regression | 0.721 ± 0.011 |
| Decision tree | 0.717 ± 0.011 |
| Naive Bayes | 0.712 ± 0.011 |
| Dummy classifier | 0.500 ± 0.000 |

**Histogram gradient boosting was the best model in this run**, although the oblique random forest was almost tied with it. The threshold chosen from the training data was **0.49**. With that threshold, histogram gradient boosting reached **0.719 ROC-AUC** and **0.665 balanced accuracy** on the test set. I would not say it is clearly better than every other model yet, because the top cross-validation scores are very close. Also, this is the same test split used in earlier weeks, so a new dataset would give a stronger check.

## Week 8 - XGBoost and feature selection

I added XGBoost and an optional voting selector inside the cross-validated pipeline. Selection is fitted only on each fold's training rows, and `min_votes` is tuned with the model. The default configuration applies it to XGBoost only.

With five outer folds, three inner folds and three Optuna trials per condition, XGBoost scored **0.726 ± 0.011 ROC-AUC with selection** and **0.728 ± 0.013 without**. The corrected paired test found no clear gain from selection (difference −0.0018, p = 0.467). The selected model kept four of thirteen transformed features: age, prior count, priors per adult year, and the age–priors interaction.

The earlier models were rerun separately on the same folds and three-trial budget. Their ranking was broadly similar to Week 7: the oblique forest scored 0.727 ± 0.012, close to selected XGBoost, while unselected XGBoost had the highest mean. I would use the full feature set for routine runs until a wider search shows a benefit from selection. Fold scores and run settings are in `results/runs.csv`.

## Week 9 - Beyond COMPAS

I chose **Challenge A**, adapting the pipeline to predict income using the Adult census dataset.

**Pipeline changes.** I added an Adult config so the same pipeline can predict income above USD 50,000. Adult skips the criminal-history features and reports false-positive rates by sex using the model's predictions. The export keeps all 2,000 prediction rows in input order. Run it with `python main.py config_adult.yaml`.

**Data findings.** Adult uses `?` for missing values in workclass (379 rows), occupation (381) and country of origin (86). I made the cleaner recognise those placeholders and added missing-value indicators for workclass and occupation because rows with those gaps were about half as likely to earn above USD 50,000. Age 17 and the capped capital gain of 99,999 are valid values, so I kept them.

**Feature engineering and selection.** I engineered missingness flags for workclass and occupation, then compared tuned XGBoost on all encoded features with tuned XGBoost using the voting selector. The selector kept 19 features that received at least two votes in the final refit:

- Numeric inputs `age`, `education_num`, `capital_gain`, `capital_loss` and `hours_per_week`.
- Anonymised inputs `v01`, `v04`, `v05`, `v06`, `v07`, `v10`, `v11`, `v13`, `v16`, `v17` and `v18`.
- One-hot categories `marital_status=Married-civ-spouse`, `occupation=Exec-managerial` and `relationship=Wife`.

**Results.** Both variants used the same five outer folds. Accuracy and F1 used a 0.50 threshold.

| Tuned XGBoost | ROC-AUC | Accuracy | F1 |
|---|---:|---:|---:|
| 19 selected features | 0.9028 | 0.8538 | 0.6472 |
| All 149 encoded features | **0.9059** | **0.8585** | **0.6619** |

Feature selection removed 130 encoded features and reduced accuracy by about 0.48 percentage points. The full-feature model performed best and met all three development targets.

[Full results](results/adult/runs.csv) · [Predictions](results/adult/predictions.csv)

## Week 10 - Missing values and deployment

I added five configurable numeric imputers: median, mean, KNN, iterative regression, and iterative random forest. Numeric columns are scaled before imputation so KNN distances use comparable units. The imputer stays inside the pipeline, so it learns only from each training fold. The chosen imputer is recorded in the scoreboard and run report.

I ran `python compare_imputers.py` with the default XGBoost settings, tuning and feature selection off, and the same five development folds for all four required imputers. The corrected paired test compares each method against median:

| Imputer | Mean ROC-AUC | Difference from median | Corrected p-value |
|---|---:|---:|---:|
| Median | 0.7199 | 0.0000 | 1.000 |
| KNN | 0.7189 | -0.0010 | 0.709 |
| Iterative | 0.7204 | +0.0005 | 0.784 |
| Random forest | 0.7188 | -0.0011 | 0.617 |

I kept **median**. Iterative imputation had the highest mean, but its 0.0005 advantage is small and the corrected paired test does not show a clear difference; median is simpler and faster. Fold scores and exact results are written to `results/imputer_comparison.csv` by the comparison command.

Run `python main.py` to train, evaluate, and save the selected fitted pipeline with its development-chosen threshold to `models/model.joblib`. Then run `python predict.py data/compas_new_people.csv predictions.csv` to predict the 20 unlabeled rows. The CSV contains `id`, the positive-class `probability`, and the final `prediction` computed using the saved custom threshold. The command cleans and engineers features as in training and returns one output row for every input row, including duplicates. The model file is ignored by Git and should be loaded only from a trusted training run with compatible library versions.

## Week 11 - Outliers and anomaly scores

**Hypothesis.** People with unusual histories may reoffend more often, but the model already sees the underlying counts, so I do not expect an anomaly score to improve its ranking much. I distinguish valid extreme values from invalid entries; the existing domain rules handle invalid values, while valid unusual people remain in training and prediction.

The optional `AnomalyScore` step fits inside each training fold after imputation and scaling, then appends one score. Isolation Forest uses every preprocessed feature; LOF uses only the scaled numeric features, with `novelty=True` to score new people. Numeric-only COMPAS has groups of up to 96 identical rows, so LOF uses `k=128`: `k=20` and `k=50` produced unstable scores reaching billions. `config.yaml` selects `none`, `isolation_forest`, or `lof`. DBSCAN is explored in `notebooks/12.1_outlier_comparison.ipynb`; its noise label is sensitive to `eps` and is not the production scoring step.

I ran `python compare_anomalies.py` with default XGBoost, no tuning or feature selection, and the same five development folds for all three options. The corrected paired test compares each score with no score:

| Anomaly feature | ROC-AUC | Difference from none | Corrected p-value | Reoffending among top 5% |
|---|---:|---:|---:|---:|
| None | 0.7199 | 0 | 1.000 | — |
| Isolation Forest | 0.7141 | -0.0058 | 0.109 | 0.747 |
| LOF, numeric only (`k=128`) | 0.7161 | -0.0038 | 0.197 | 0.623 |

The overall development-set reoffending rate was 0.451. The top 5% by Isolation Forest reoffended at 0.747, versus 0.623 for numeric-only LOF. Their notions of unusual differ. Neither improved this model's ROC-AUC, so I keep `anomaly.method: none` by default. These comparisons are exploratory and use the same reused dataset; they do not establish a general causal effect. Exact fold scores are in `results/anomaly_comparison.csv`.

The notebook plots score distributions, top-percentile thresholds, LOF scores at `k=5,20,50`, a DBSCAN `eps` sweep, and a two-dimensional view of flagged people. Removing anomalous people, clipping counts, and imputing valid extremes remain separate experiments; none is automatically justified by an anomaly flag.

## Week 13 — Explaining the COMPAS model

I ran all ten COMPAS candidates on the existing five development folds with tuning disabled, as in the notebook's quick run. **Gradient boosting** ranked first with **0.724 ± 0.015 ROC-AUC** across folds and scored **0.717 ROC-AUC** on the held-out test split. I refit it on all development rows and explained its predicted probability of two-year reoffending.

### Global importance

Permutation importance uses five shuffles per feature on each fold's validation rows. TreeSHAP uses 1,000 development rows and a reference sample of 100 development rows. Both methods ranked the same three inputs in the same order.

| Rank | Feature | Permutation ROC-AUC drop, mean ± fold SD | Mean absolute SHAP, percentage points |
|---|---|---:|---:|
| 1 | Priors per adult year | 0.1160 ± 0.0088 | 10.89 |
| 2 | Age | 0.0274 ± 0.0054 | 4.23 |
| 3 | Age × prior count | 0.0153 ± 0.0171 | 3.75 |

![Permutation importance and mean absolute SHAP side by side](images/notebook14/rankings.png)

In the age dependence plot, age raised the predicted probability for the youngest rows and generally lowered it from the mid-thirties onward. In the. priors plot, zero to two priors generally pushed the prediction down, while larger counts tended to push it up. The plots show contributions across observed rows. Age and prior count also feed related engineered features, so the model can distribute their contributions across several columns. [Age plot](images/notebook14/shap_dependence_age.png) · [Priors plot](images/notebook14/shap_dependence_priors_count.png) · [SHAP beeswarm](images/notebook14/shap_beeswarm.png) · [Full rankings CSV](images/notebook14/rankings.csv)

### Two individual predictions

- **Person 9783, 85.0%.** At age 23 with six priors, the person had one prior per adult year. SHAP assigned that rate **+28.9 percentage points** above the **47.0%** reference probability, with the under-25 age group adding **+3.0 points**. LIME also highlighted the high rate, age 25 or under, and more than four priors. Its fidelity was **R² = 0.60**, and its local estimate of **91.6%** was higher than the pipeline's prediction. [SHAP and LIME for 9783](images/notebook14/person_9783.png)
- **Person 2656, 18.6%.** At age 58 with one prior, the low rate of priors per adult year contributed **−18.1 percentage points** and age contributed **−9.6 points** in SHAP. LIME agreed on the direction of both factors. Its estimate was **30.9%** with **R² = 0.26**, so SHAP provides the more reliable account for this row. [SHAP and LIME for 2656](images/notebook14/person_2656.png)

With `explain.enabled: true`, `python main.py` exports the PNGs, rankings CSV, and explanation text to a new `results/explain_<run_id>/` directory. Set `tuning.enabled: false` to reproduce the untuned comparison above. Use `explain.ids` to choose the development rows for the local explanations.
