# Neuron Lab — Digit Recognizer

A tiny neural network — **64 inputs → 12 ReLU hidden neurons → 10 Softmax outputs** — built with
plain HTML, CSS, and JavaScript (no frameworks, no build tools). It trains live in your browser
using real backpropagation and gradient descent, then lets you draw a digit and predict it.

## Project structure

```
digit-recognizer/
├── index.html   → page structure
├── style.css    → all styling
├── script.js    → dataset, neural network, training loop, UI logic
└── README.md
```

## What it demonstrates

Data → Tensors → Forward Pass (ReLU + Softmax) → Loss (Cross-Entropy) → Optimizer
(Gradient Descent) → Epochs → Predict — the full deep learning pipeline in ~250 lines of JS.

## How to preview after cloning

No installation or build step needed — it's plain HTML/CSS/JS.

### Option A: Just open it (fastest)
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```
Then double-click `index.html`, or drag it into your browser.

### Option B: Local server (recommended — avoids any browser file-access quirks)
Using Python (already on most systems):
```bash
python3 -m http.server 8000
```
Then open **http://localhost:8000** in your browser.

Or using VS Code:
1. Install the **Live Server** extension
2. Right-click `index.html` → **Open with Live Server**

### Option C: GitHub Pages (share it with a public link)
1. Push this folder to a GitHub repo
2. Go to **Settings → Pages**
3. Set source to your `main` branch, root folder
4. Your project will be live at `https://<your-username>.github.io/<your-repo>/`

## How to use it

1. Click **Train Model** — watch the loss curve drop over 250 epochs
2. Draw a digit (0–9) on the 8×8 grid by clicking/dragging
3. Click **Predict →** to see the probability for each digit and which hidden neurons activated
4. Click **Clear** to try another digit

## Notes

- Trains on hand-built 8×8 templates with random noise added — not the full MNIST dataset —
  so it's meant for learning the concepts, not production accuracy.
- Everything (matrix multiply, ReLU, Softmax, cross-entropy loss, backprop, gradient descent)
  is implemented from scratch in `script.js` with no external ML libraries.
