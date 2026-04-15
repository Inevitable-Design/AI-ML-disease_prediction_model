# Recommendations

A beginner-friendly write-up of one issue we found while testing the web
UI, why it happens, and three ways to fix it (easiest → most proper).

---

## The symptom (pun intended)

When you type patient data into the web UI, the answer almost never
changes. For example:

```
Age:             20
Gender:          male
Blood pressure:  180
Glucose level:   160
BMI:             40
Symptoms:        fatigue, thirst
```

Response:

```json
{
  "class_probabilities": { "Diabetes": 0, "Not Diabetes": 1 },
  "predicted_class": "Not Diabetes"
}
```

You'd expect someone with BP 180, glucose 160, BMI 40 to at least be
*suspicious* for diabetes — but the model says "100% not diabetes".
Changing age / BP / glucose / BMI to anything you want: same answer.

## What's actually going on

**The model isn't broken — it's doing exactly what it was trained to do.
The problem is that what it was trained to do is very narrow.** Two
things combine to cause this:

### 1. The model only looks at the Symptoms text

Our training dataset (`data/healthcare_disease_dataset.csv`) has just
**240 rows**, evenly split across three diseases (80 Flu, 80
HeartDisease, 80 Diabetes). Each disease has its own set of symptom
strings that are basically one-to-one with the label. For example,
every Diabetes row uses some combination of these tokens:

```
blurred_vision, fatigue, frequent_urination, increased_thirst,
slow_healing_cuts, tingling_feet, weight_loss
```

Because the symptoms completely give the answer away, the decision
tree can hit **100% accuracy** just by memorizing those words. So it
does. Age, BP, Glucose, and BMI end up being ignored — the tree never
needs to split on them.

> This is called **overfitting**. The model learned the training data
> so well it can't generalise. With 240 synthetic rows, this is almost
> unavoidable.
>
> Read more: <https://scikit-learn.org/stable/auto_examples/model_selection/plot_underfitting_overfitting.html>

### 2. The symptom tokenizer matches literal strings

In `train_model.py`, the symptoms are turned into features with:

```python
TfidfVectorizer(token_pattern=r"[^,\s]+", ngram_range=(1, 2), min_df=1)
```

That regex means "a token is anything separated by commas or spaces".
So `increased_thirst` is **one** token — not two. When you type
`thirst`, the model has literally never seen that word before and
treats it as noise. The tree then falls through to its default branch,
which is "Not Diabetes".

> Read more about TF-IDF: <https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html>

### Proof

Same Age/BP/Glucose/BMI, only the Symptoms field changes:

| Symptoms                                 | Prediction    |
| ---------------------------------------- | ------------- |
| `fatigue, thirst`                        | Not Diabetes  |
| `thirst`                                 | Not Diabetes  |
| `increased_thirst`                       | **Diabetes**  |
| `fatigue, increased_thirst`              | **Diabetes**  |
| `frequent_urination`                     | **Diabetes**  |
| *(empty)*                                | Not Diabetes  |

The model isn't ignoring you — it's just looking for a very specific
vocabulary.

---

## Recommendation 1 — Quickest fix: use the vocabulary it knows

**Effort:** 0 minutes. **Requires retraining:** no.

Just type symptoms using the exact tokens the training data uses. The
full list of Diabetes-indicating tokens the current model recognises:

```
blurred_vision
fatigue
frequent_urination
increased_thirst
slow_healing_cuts
tingling_feet
weight_loss
```

Example that flips the prediction to Diabetes:

```
increased_thirst, frequent_urination, fatigue
```

A nice small upgrade: add a hint underneath the Symptoms box in
`webui/index.html` listing the tokens the model accepts, so users of
the UI don't have to guess. One-line change:

```html
<small>Try: increased_thirst, frequent_urination, weight_loss</small>
```

> MDN on `<small>`: <https://developer.mozilla.org/en-US/docs/Web/HTML/Element/small>

---

## Recommendation 2 — Better fix: split underscores during training

**Effort:** a few lines. **Requires retraining:** yes (one command).

The real problem with tokens like `increased_thirst` is that they're
stored as one chunk. If we strip the underscores before the
`TfidfVectorizer` sees the text, `increased_thirst` becomes two tokens
(`increased`, `thirst`). Then plain English inputs like `"fatigue,
thirst"` will actually hit the vocabulary.

In `train_model.py`, edit `_symptom_text` to add one more `.str.replace`:

```python
def _symptom_text(series: pd.Series) -> pd.Series:
    return (
        series.fillna("")
        .astype(str)
        .str.lower()
        .str.replace(r"[;/|]+", ",", regex=True)
        .str.replace(r"_", " ", regex=True)        # NEW: underscores -> spaces
        .str.replace(r"\s*,\s*", ",", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )
```

Then retrain once (this rewrites `best_disease_model.pkl`):

```bash
cd disease_prediction_model
source venv/Scripts/activate
python train_model.py data/healthcare_disease_dataset.csv
```

After retraining, `"fatigue, thirst"` will actually match the
`thirst` token inside `increased thirst`, so the UI will respond to
plain-English input.

> pandas `.str.replace` docs:
> <https://pandas.pydata.org/docs/reference/api/pandas.Series.str.replace.html>

**Heads up:** because the training data still encodes the label
almost perfectly via symptoms, the model will still mostly rely on
the symptom words. You'll get more forgiving input parsing, but you
won't magically get a model that uses Age/BP/Glucose/BMI. For that,
you need Recommendation 3.

---

## Recommendation 3 — The real fix: use a better dataset

**Effort:** significant. **Requires retraining:** yes.

The fundamental issue is the dataset, not the code:

- **Only 240 rows.** Any model will either underfit or memorize.
- **Symptoms are perfectly correlated with the disease.** The model
  never has any reason to learn that high glucose or high BMI
  matter.
- **The dataset is synthetic.** It's a teaching toy, not real patient
  data.

If you want a model that actually looks at the numeric features, you
need a dataset where the answer isn't given away by the symptom words.
A few beginner-friendly starting points:

- **Pima Indians Diabetes dataset** (classic, numeric only, ~768 rows):
  <https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database>
- **UCI ML repository** (many medical datasets):
  <https://archive.ics.uci.edu/datasets>
- **Kaggle's healthcare tag**:
  <https://www.kaggle.com/datasets?tags=13302-Healthcare>

With a dataset like Pima (no symptom text at all, just numeric vitals),
you'd drop the TF-IDF branch from `train_model.py` and the model would
*have* to learn from Age/BP/Glucose/BMI. That's when the predictions
will start reacting to changes in those fields the way you expected.

> scikit-learn has a nice general guide on choosing an estimator:
> <https://scikit-learn.org/stable/tutorial/machine_learning_map/index.html>

---

## Summary

| Recommendation                | Effort   | Retrain? | Result                                            |
| ----------------------------- | -------- | -------- | ------------------------------------------------- |
| 1. Use known tokens / UI hint | 0 min    | No       | UI becomes predictable; no model change           |
| 2. Split underscores + retrain | ~5 min  | Yes      | Accepts plain-English symptoms                    |
| 3. Swap in a real dataset     | A while  | Yes      | Model actually uses numeric patient features      |

Start with **1** so the UI is usable today, then do **2** when you're
comfortable re-running `train_model.py`. Save **3** for when you want
to turn this from a learning project into something more realistic.
