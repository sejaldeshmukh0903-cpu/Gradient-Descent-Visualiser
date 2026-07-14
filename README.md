# Gradient Descent Visualiser 📉

An interactive tool that shows exactly how neural networks learn — animating an optimiser navigating a 3D loss surface in real time.

## What It Shows

- **3D loss surface** — the mathematical landscape the model is trying to descend
- **Animated ball** — the optimiser finding its way to the minimum
- **Live loss curve** — how loss drops with each training step
- **Live stats** — current position, loss value, % reduction

## Controls

| Control | What it does |
|---|---|
| Loss Surface | Switch between 3 classic optimisation landscapes |
| Optimiser | Compare SGD, Momentum, Adam, RMSProp side by side |
| Learning Rate | See what happens when lr is too high or too low |
| Animation Speed | Slow down to study each step |

## Surfaces

- **Simple Bowl** — clean quadratic surface, ideal for understanding basics
- **Rosenbrock (Banana)** — curved valley, classic ML benchmark
- **Beale Function** — tricky narrow valley, shows why Adam > SGD

## How to Run

```bash
pip install dash dash-bootstrap-components plotly numpy
python app.py
```
Then open **http://127.0.0.1:8050** in your browser.

## The Maths

Each optimiser implements a different update rule:

**SGD:** `w = w - lr × ∇L`

**Momentum:** `v = 0.9v - lr × ∇L`, `w = w + v`

**Adam:** Adapts learning rate per parameter using first and second moment estimates of the gradient — the most widely used optimiser in deep learning.

**RMSProp:** Divides learning rate by a running average of recent gradient magnitudes.

![SGD vs Adam](sgd_vs_adam.gif)


## Key Insight

The same loss surface looks completely different to different optimisers. Adam reaches the minimum in far fewer steps than SGD on curved surfaces — this is exactly why it dominates modern deep learning.

## Tech Stack

`Plotly Dash` · `NumPy` · `Python`
