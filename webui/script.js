// ---------------------------------------------------------------------------
// script.js
// ---------------------------------------------------------------------------
// This file runs in the browser when index.html loads. Its only job is to:
//   1. Wait for the user to click the "Predict" button.
//   2. Read the values out of the form.
//   3. Send them to the Flask server as JSON.
//   4. Show whatever the server sends back.
// ---------------------------------------------------------------------------

// The address of the Flask server. If you change the port in app.py, change
// it here too. `127.0.0.1` means "this same computer".
const API_URL = "http://127.0.0.1:5000/predict";

// `document.getElementById` finds an element in the page by its `id` attribute.
// We grab the form and the result box once, at the top, so we don't have to
// look them up again every time the user clicks the button.
const form = document.getElementById("predict-form");
const resultBox = document.getElementById("result");

// `addEventListener("submit", ...)` runs our function every time the form is
// submitted (i.e. the user clicks Predict or presses Enter).
form.addEventListener("submit", async (event) => {
  // By default, submitting a form makes the browser reload the page.
  // We don't want that — we want to handle the submission ourselves.
  event.preventDefault();

  // Build the object we're going to send. The KEY NAMES here must match
  // what the Flask endpoint expects (see app.py -> /predict).
  // `Number(...)` converts the text in the input box into an actual number,
  // because <input type="number"> still gives us a string.
  const payload = {
    age: Number(document.getElementById("age").value),
    gender: document.getElementById("gender").value,
    blood_pressure: Number(document.getElementById("blood_pressure").value),
    glucose_level: Number(document.getElementById("glucose_level").value),
    bmi: Number(document.getElementById("bmi").value),
    symptoms: document.getElementById("symptoms").value,
  };

  // Show a temporary message so the user knows something is happening.
  resultBox.textContent = "Calling the server...";

  try {
    // `fetch` is the built-in way browsers make HTTP requests.
    // We're sending a POST request with a JSON body.
    const response = await fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload), // turn our JS object into a JSON string
    });

    // `response.json()` reads the server's reply and parses it as JSON.
    const data = await response.json();

    // If the server returned an error status (e.g. 400), show the error
    // message it gave us instead of pretending it worked.
    if (!response.ok) {
      resultBox.textContent = "Error: " + (data.error || response.statusText);
      return;
    }

    // Pretty-print the JSON so it's easy to read in the result box.
    // `JSON.stringify(obj, null, 2)` means "indent with 2 spaces".
    resultBox.textContent = JSON.stringify(data, null, 2);
  } catch (err) {
    // This `catch` runs if the request couldn't be made at all — most
    // commonly because the Flask server isn't running, or because of a
    // CORS problem. Show the real error so it's easy to debug.
    resultBox.textContent =
      "Could not reach the server.\n" +
      "Is `python app.py` running?\n\n" +
      "Details: " + err.message;
  }
});
