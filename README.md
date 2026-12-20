# Which services make an airline passenger satisfied?

**Summary.** A Random Forest predicts whether a passenger is satisfied with **96.4% accuracy on data it never saw** (CV 96.4%, ROC-AUC 0.995). A model that always answers "not satisfied" already gets 56.6%, so that is the number to beat. Online boarding, in-flight wi-fi and type of travel carry most of the signal. Wi-fi has a threshold effect: 33% of passengers are satisfied at rating 1, 99% at rating 5.

Before trusting the model I ran three checks: against a baseline, on held-out data, and on the meaning of each value. The third one found a probable data artefact (see *Limits*).

Final project of the Data Science, Analytics & AI master (start2impact). Notebook and slides are in Italian.

## The business question
Which service levers predict whether a passenger ends up satisfied? Can a model separate satisfied passengers from neutral or dissatisfied ones reliably?

## Data
129,880 survey answers with 22 features. The layout matches the public "Airline Passenger Satisfaction" dataset on Kaggle. The data is **not included** here. Download it and place `train.csv` and `test.csv` in `data/raw/airline_satisfaction/`.

## Approach
1. Merge train and test, then a stratified 80/20 re-split
2. EDA: outliers, VIF, χ², effect sizes
3. Feature selection: χ², mutual information, t-test
4. Six models compared on two paths: all features vs the four t-test features
5. Model chosen in cross-validation (GridSearchCV), never on the test set
6. Test-set evaluation with Wilson confidence intervals and McNemar's test

## Key results
All numbers are in `data/processed/risultati.json`.

| | Path 1 · all features | Path 2 · 4 features |
|---|---|---|
| Best model | Random Forest | Random Forest = Decision Tree |
| Test accuracy | 0.9635 (CV 0.9644) | 0.8668 (CV 0.8694) |
| ROC-AUC | 0.9946 | 0.9380 |

- Majority-class baseline: 0.5655.
- Errors on 25,976 test passengers: 280 false "satisfied", 668 false "not satisfied".
- Path 2 hits a ceiling of about 87%: four features allow only 185 distinct profiles.

![Satisfied share by wi-fi rating](presentation/img/wifi.png)

## Limits
- **Wi-fi rated 0 means "not rated", and 99.7% of those passengers are satisfied.** Their profile (mostly business class, business travel) explains at most 72%. It is probably an artefact of how the dataset was built, and the model uses it. I could not check the source, so it stays here as a limit.
- Service ratings come from the same questionnaire as the satisfaction answer: the model explains *what weighs*, it cannot predict satisfaction before the flight.
- Associations, not causal effects. "Better wi-fi raises satisfaction" needs an experiment.
- One random seed (42), no seed analysis.
- The four features of path 2 were selected on the whole training set, then used in its cross-validation: that CV estimate is slightly optimistic. The test estimate is not affected.

## How to run
About 5 minutes; the grid search takes most of it.

```bash
conda env create -f environment.yml && conda activate finale_ds
python build/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=1800 notebooks/Progetto_Finale_DS.ipynb
cd presentation && python build_deck.py && ./print_pdf.sh
```

`src/eda_toolkit/` is a small EDA helper library of mine (later renamed `edaudit`), bundled here so that the notebook runs as-is.

## Stack
Python (pandas, scikit-learn, scipy, statsmodels)

## License
Code: MIT. Report and slides: © Giulia De Marco.
