# Disease Prediction — Flask API + Simple Web UI

A beginner-friendly wrapper around an existing scikit-learn disease
prediction model. The original project was a command-line script; this
README documents the two additions that turn it into a small web app:

1. A **Flask HTTP server** (`disease_prediction_model/app.py`) that loads
   the trained model once at startup and exposes it as a JSON API.
2. A **tiny web UI** (`webui/`) — a single HTML page plus one JavaScript
   file — that calls the API using `fetch` and shows the result.

Nothing fancy. No build step, no frameworks, no npm. Just Python + a
browser.

---

## Project layout

```
AI-ML-disease_prediction_model/
├── disease_prediction_model/
│   ├── app.py                  Flask server (NEW)
│   ├── predict_disease.py      original CLI script (unchanged)
│   ├── train_model.py          training script (unchanged)
│   ├── best_disease_model.pkl  trained model artifact
│   ├── requirements.txt        now also lists flask
│   └── venv/                   local virtualenv (gitignored)
└── webui/
    ├── index.html              the form (NEW)
    └── script.js               fetch() call to /predict (NEW)
```

---

## Setup (one time)

From the repo root:

```bash
cd disease_prediction_model
python -m venv venv
source venv/Scripts/activate     # Windows bash / git-bash
# or:  venv\Scripts\activate.bat  # Windows cmd
# or:  venv\Scripts\Activate.ps1  # PowerShell
pip install -r requirements.txt
```

`requirements.txt` installs:

| Package        | Why                                                |
| -------------- | -------------------------------------------------- |
| `pandas`       | build the single-row DataFrame the model expects   |
| `scikit-learn` | the library the model was trained with             |
| `joblib`       | load `best_disease_model.pkl` from disk            |
| `flask`        | the HTTP server (added for this project)           |

Docs:
- Python virtual environments — <https://docs.python.org/3/library/venv.html>
- pip — <https://pip.pypa.io/en/stable/>

---

## Running the API

With the venv activated:

```bash
python app.py
```

You should see something like:

```
 * Running on http://127.0.0.1:5000
```

Leave this terminal open — it's your server.

### Endpoints

| Method | Path       | What it does                                    |
| ------ | ---------- | ----------------------------------------------- |
| `GET`  | `/`        | Welcome message + an example request body      |
| `POST` | `/predict` | Takes patient JSON, returns a prediction       |

### Example request

Request body (`Content-Type: application/json`):

```json
{
  "age": 45,
  "gender": "male",
  "blood_pressure": 130,
  "glucose_level": 110,
  "bmi": 27.5,
  "symptoms": "fatigue, thirst"
}
```

Response:

```json
{
  "predicted_class": "Diabetes",
  "focused_disease": "Diabetes",
  "class_probabilities": {
    "Diabetes": 0.82,
    "Healthy": 0.18
  }
}
```

If a field is missing or the body isn't JSON, you'll get a `400` with an
`error` message explaining what was wrong.

### Calling it from the terminal

**PowerShell:**

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:5000/predict -Method Post `
  -ContentType "application/json" `
  -Body '{"age":45,"gender":"male","blood_pressure":130,"glucose_level":110,"bmi":27.5,"symptoms":"fatigue, thirst"}'
```

**bash / git-bash:**

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":45,"gender":"male","blood_pressure":130,"glucose_level":110,"bmi":27.5,"symptoms":"fatigue, thirst"}'
```

> On PowerShell, `curl` is an alias for `Invoke-WebRequest` and won't
> parse `-d` the way real curl does. Use `curl.exe` (the actual binary)
> or `Invoke-RestMethod` instead.

Docs:
- Flask quickstart — <https://flask.palletsprojects.com/en/stable/quickstart/>
- `request.get_json()` — <https://flask.palletsprojects.com/en/stable/api/#flask.Request.get_json>
- `jsonify` — <https://flask.palletsprojects.com/en/stable/api/#flask.json.jsonify>

---

## How `app.py` works (short tour)

1. **Import helpers from `predict_disease.py`.** We reuse
   `resolve_model_path`, `_extract_model_and_features`, and
   `_map_feature_values` so there's no duplicated logic.
2. **Re-attach `_symptom_text`.** The pickled model references a helper
   called `_symptom_text` that lives in `train_model.py` and was
   originally defined in `__main__`. Before calling `joblib.load(...)`
   we import that function and stick it onto the current `__main__`
   module so unpickling works.
3. **Load the model once.** Loading is slow, so we do it at import time,
   not per-request.
4. **Define two routes** — `GET /` (docs) and `POST /predict` (the
   actual prediction). `/predict` validates the required fields,
   converts them to floats/strings, builds a single-row `DataFrame`,
   and calls `model.predict(...)` plus `model.predict_proba(...)` if
   available.
5. **CORS headers.** An `@app.after_request` hook adds
   `Access-Control-Allow-*` headers so the browser UI (which loads from
   `file://` or a different port) is allowed to call the API. There's
   also an `OPTIONS /predict` route for the browser's preflight. This is
   wide open (`*`) on purpose for local dev — do **not** leave it like
   this on a public server.

Docs:
- joblib `load` — <https://joblib.readthedocs.io/en/latest/generated/joblib.load.html>
- Pickle + `__main__` gotcha — <https://docs.python.org/3/library/pickle.html#what-can-be-pickled-and-unpickled>
- CORS explained — <https://developer.mozilla.org/en-US/docs/Web/HTTP/CORS>

---

## Running the Web UI

The UI is just two static files. The easiest way:

1. Make sure `python app.py` is still running in its terminal.
2. Double-click `webui/index.html` to open it in your browser.
3. The form is pre-filled with sensible values — click **Predict**.
4. The JSON the server returns is displayed in the grey box below the
   form.

If you prefer serving it instead of opening from disk:

```bash
cd webui
python -m http.server 8000
# then visit http://127.0.0.1:8000
```

Either way works because of the CORS headers added in `app.py`.

### What's in the UI

**`index.html`** — one `<form>` with six inputs (age, gender, blood
pressure, glucose level, BMI, symptoms), a submit button, and a `<pre>`
block where the result is printed. Styles are inlined so beginners only
have to deal with two files.

**`script.js`** — attaches a `submit` listener to the form:

```js
form.addEventListener("submit", async (event) => {
  event.preventDefault();            // stop the page reloading
  const payload = { /* read inputs */ };
  const response = await fetch(API_URL, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await response.json();
  resultBox.textContent = JSON.stringify(data, null, 2);
});
```

Key names in `payload` MUST match what `/predict` expects
(`age`, `gender`, `blood_pressure`, `glucose_level`, `bmi`, `symptoms`).

Docs:
- `fetch` API — <https://developer.mozilla.org/en-US/docs/Web/API/Fetch_API/Using_Fetch>
- `addEventListener` — <https://developer.mozilla.org/en-US/docs/Web/API/EventTarget/addEventListener>
- `async` / `await` — <https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Statements/async_function>
- `JSON.stringify` — <https://developer.mozilla.org/en-US/docs/Web/JavaScript/Reference/Global_Objects/JSON/stringify>

---

## Troubleshooting

**`AttributeError: Can't get attribute '_symptom_text' on <module '__main__' ...>`**
You're running a Python that doesn't have the `_symptom_text` import
shim. Make sure you're running the updated `app.py` from this repo and
that `train_model.py` is in the same folder.

**`Could not reach the server` in the web UI**
`python app.py` probably isn't running, or it crashed at startup. Check
the terminal where you started it.

**CORS error in the browser console**
The CORS headers in `app.py` should handle this. Double-check you're
running *this* `app.py` and not an older copy, and that the browser
isn't caching an old response (hard-reload with Ctrl+F5).

**PowerShell `curl` returns `"error": "Request body must be JSON."`**
See the warning above — use `curl.exe` or `Invoke-RestMethod`.

**Using the wrong Python**
If you see packages missing, you're probably using your system Python
instead of the venv. Re-activate with
`source venv/Scripts/activate` (or the PowerShell/cmd equivalent) and
try again.

---

## What was changed in this pass

| File                                         | Change                                           |
| -------------------------------------------- | ------------------------------------------------ |
| `disease_prediction_model/app.py`            | **new** — Flask server + CORS                    |
| `disease_prediction_model/requirements.txt`  | added `flask>=3.0`                               |
| `webui/index.html`                           | **new** — simple form                            |
| `webui/script.js`                            | **new** — `fetch` call to `/predict`             |
| `.gitignore`                                 | ignore `__pycache__/` and `venv/`                |
| `README.md`                                  | this file                                        |

Nothing in `predict_disease.py`, `train_model.py`, or the model
artifact was modified.
