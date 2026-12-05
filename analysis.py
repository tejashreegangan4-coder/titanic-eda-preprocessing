# %% [markdown]
# # Titanic: exploring and preparing data for machine learning
#
# **Goal:** take a raw, messy dataset and turn it into clean, model-ready features, explaining every decision.
# The question behind the data: *who was more likely to survive the Titanic?*
#
# **Steps:** load → understand → missing values → outliers → visual exploration → feature engineering → encoding and scaling → a quick baseline model to prove the cleaned data works.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
pd.set_option("display.width", 120)
RANDOM_STATE = 42

df = pd.read_csv("data/titanic.csv")
print(df.shape)
df.head()

# %% [markdown]
# ## 1. Understand the columns
# Several columns repeat the same information in another form:
# `alive` = `survived`, `class` = `pclass`, `embark_town` = `embarked`, and `who` / `adult_male` are derived from sex and age.
# Keeping duplicates would **leak the answer** (`alive`) or double-count information, so they get dropped.

# %%
df.info()

# %%
df = df.drop(columns=["alive", "class", "embark_town", "who", "adult_male"])
df.describe(include="all").T

# %% [markdown]
# ## 2. Missing values

# %%
missing = df.isna().sum().sort_values(ascending=False)
pd.DataFrame({"missing": missing, "percent": (missing / len(df) * 100).round(1)}).query("missing > 0")

# %% [markdown]
# Three different problems, three different fixes:
# - **deck** is missing for ~77% of passengers: too much to fill in. Instead, keep the *fact* that a deck was recorded (`has_deck`), which hints at a cabin and ticket class.
# - **age** is missing for ~20%: fill with the **median age of passengers of the same sex and class**, which is more accurate than one overall median.
# - **embarked** is missing for 2 rows: fill with the most common port.

# %%
df["has_deck"] = df["deck"].notna().astype(int)
df = df.drop(columns=["deck"])

df["age"] = df.groupby(["sex", "pclass"])["age"].transform(lambda s: s.fillna(s.median()))
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

print("Median age used per group:")
print(df.groupby(["sex", "pclass"])["age"].median().unstack())
print("\nMissing values left:", int(df.isna().sum().sum()))

# %% [markdown]
# ## 3. Outliers in fare
# Fares are very skewed: most people paid little, a few paid a lot. Using the 1.5 × IQR rule we can *see* the outliers,
# but these are **real fares** (first-class suites), not errors, so we keep them and use a log scale instead.

# %%
q1, q3 = df["fare"].quantile([0.25, 0.75])
upper = q3 + 1.5 * (q3 - q1)
print(f"IQR upper fence: {upper:.1f}; passengers above it: {(df['fare'] > upper).sum()}")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
sns.histplot(df["fare"], bins=40, ax=axes[0]).set_title("Fare (raw): long right tail")
sns.histplot(np.log1p(df["fare"]), bins=40, ax=axes[1]).set_title("log(1 + fare): much more even")
plt.tight_layout()
plt.show()
df["log_fare"] = np.log1p(df["fare"])

# %% [markdown]
# ## 4. Who survived? Visual exploration

# %%
print(f"Overall survival rate: {df['survived'].mean():.1%}")
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
sns.barplot(data=df, x="sex", y="survived", ax=axes[0], errorbar=None).set_title("By sex")
sns.barplot(data=df, x="pclass", y="survived", ax=axes[1], errorbar=None).set_title("By ticket class")
sns.histplot(data=df, x="age", hue="survived", bins=30, multiple="stack", ax=axes[2]).set_title("By age")
for ax in axes[:2]:
    ax.set_ylabel("survival rate")
plt.tight_layout()
plt.show()

# %%
pd.crosstab([df["sex"], df["pclass"]], df["survived"], normalize="index").round(2).rename(columns={0: "died", 1: "survived"})

# %% [markdown]
# "Women and children first" shows clearly: about 74% of women survived vs about 19% of men, and class mattered a lot within each sex.

# %% [markdown]
# ## 5. Feature engineering

# %%
df["family_size"] = df["sibsp"] + df["parch"] + 1
df["is_child"] = (df["age"] < 16).astype(int)
df["alone"] = df["alone"].astype(int)

sns.barplot(data=df, x="family_size", y="survived", errorbar=None)
plt.title("Survival by family size: small families did best")
plt.ylabel("survival rate")
plt.show()

# %% [markdown]
# ## 6. Encoding and correlation
# Text categories become numbers with **one-hot encoding** (`drop_first=True` avoids a redundant column).

# %%
model_df = pd.get_dummies(
    df.drop(columns=["fare"]), columns=["sex", "embarked"], drop_first=True, dtype=int
)
plt.figure(figsize=(9, 7))
sns.heatmap(model_df.corr(), annot=True, fmt=".2f", cmap="vlag", center=0, cbar=False)
plt.title("Correlation of the prepared features")
plt.tight_layout()
plt.show()
model_df.head()

# %% [markdown]
# ## 7. Does the cleaning pay off? A quick baseline
# Split the data **before** scaling, fit the scaler on the training set only (so no test information leaks in),
# then train a simple logistic regression.

# %%
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report

X = model_df.drop(columns=["survived"])
y = model_df["survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)
pred = model.predict(X_test)

baseline = y_test.value_counts(normalize=True).max()
cv = cross_val_score(model, X, y, cv=5)
print(f"Always guess 'died' baseline: {baseline:.1%}")
print(f"Logistic regression test accuracy: {accuracy_score(y_test, pred):.1%}")
print(f"5-fold cross-validation accuracy: {cv.mean():.1%} ± {cv.std():.1%}")
print(classification_report(y_test, pred, target_names=["died", "survived"]))

# %%
coefs = pd.Series(model[-1].coef_[0], index=X.columns).sort_values()
coefs.plot.barh(figsize=(7, 4.5), title="What pushes the prediction toward survival (scaled coefficients)")
plt.axvline(0, color="grey", lw=1)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 8. Save the clean dataset

# %%
model_df.to_csv("data/titanic_clean.csv", index=False)
print("Saved data/titanic_clean.csv with shape", model_df.shape)

# %% [markdown]
# ## Takeaways
# - Drop columns that **repeat or leak** the target before anything else.
# - Treat each missing column on its own terms: flag it, fill it by group, or fill with the mode.
# - Not every outlier is an error: here, transforming beat deleting.
# - Fit scalers and encoders on **training data only**.
# - Clean, well-chosen features let even a simple model beat the "always guess died" baseline by a wide margin.
