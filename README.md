# Titanic: exploratory data analysis and preprocessing

Turning a raw, messy dataset into clean, model-ready features, with every decision explained.

**Notebook:** [`analysis.ipynb`](analysis.ipynb) (the readable source is [`analysis.py`](analysis.py))

## Dataset
The Titanic passenger list (891 passengers) from the [seaborn-data](https://github.com/mwaskom/seaborn-data) repository, in `data/titanic.csv`.
The question behind the data: who was more likely to survive?

## What the notebook does
1. **Removes leaky and duplicate columns:** `alive` repeats the answer; `class`, `embark_town`, `who` and `adult_male` repeat other columns.
2. **Handles missing values, one column at a time:**
   - `deck` (77% missing) becomes a `has_deck` flag.
   - `age` (20% missing) is filled with the median age for the same sex and class.
   - `embarked` (2 missing) is filled with the most common port.
3. **Checks outliers:** 116 fares sit above the 1.5 × IQR fence, but they're genuine first-class fares, so they're log-transformed instead of deleted.
4. **Explores visually:** survival by sex, class, age and family size.
5. **Engineers features:** `family_size`, `is_child`, `log_fare`.
6. **Encodes and scales:** one-hot encoding, with scaling fitted on the training data only.
7. **Runs a baseline model** to show the cleaned data works.

## Results
| | Accuracy |
|---|---|
| Always guess "died" | 61.5% |
| Logistic regression on the cleaned features (test set) | **80.4%** |
| 5-fold cross-validation | 79.7% ± 1.6% |

Key findings: about 74% of women survived vs 19% of men, ticket class mattered within each sex, and small families did best.

## Run it yourself
```bash
pip install -r requirements.txt
jupyter notebook analysis.ipynb
```
