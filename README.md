# Adversarial Training

Hardening an image classifier so adversarial examples stop working. I built this while studying AI
red teaming and model defense (HackTheBox COAE). It is the defensive counterpart to
[adversarial-examples](https://github.com/yam0822/adversarial-examples): train on perturbed inputs,
and the model learns to resist them.

![Accuracy under FGSM attack: the baseline collapses while the adversarially trained model holds up](robustness.png)

## The idea

A classifier trained only on clean data is brittle. FGSM and similar attacks add perturbations too
small to see, and accuracy falls off a cliff. Input filters cannot help, because an adversarial image
looks identical to a clean one; the fix has to live inside the model.

Adversarial training does exactly that. Every batch, it crafts fresh adversarial examples against the
current model (at a randomly chosen perturbation budget) and trains on them alongside the clean data.
Robustness becomes something the model learns, not a layer bolted on top.

## What this does

[`robust.py`](robust.py) holds the defense: a `LeNet5`, FGSM and iterative FGSM, an adversarial
accuracy metric, and `train_adversarial`, which mixes clean and adversarial batches across a spread of
epsilons. [`demo.py`](demo.py) trains a clean baseline and an adversarially trained model, then
compares how they hold up as the attack strength grows.

## Results

Same LeNet5, trained clean versus adversarially, measured under FGSM (accuracy, so higher is more
robust):

| FGSM epsilon | baseline | adversarially trained |
|---:|---:|---:|
| 0.1 | 88.1% | 93.2% |
| 0.2 | 79.1% | 90.5% |
| 0.3 | 66.0% | 86.5% |
| 0.4 | 51.2% | 81.7% |
| 0.5 | 34.6% | 75.7% |

Clean accuracy is essentially unchanged (95.9% vs 96.9%), so the robustness is close to free. (Numbers
from a short CPU run; a full run widens the gap.)

## Run it

```bash
pip install -r requirements.txt
python demo.py
```

Trains both models, prints the table above, and saves `robustness.png`. A GPU helps but is not
required; MNIST and LeNet5 are small.

## Files

- `robust.py` — the attacks, the adversarial accuracy metric, and `train_adversarial` (the defense)
- `mnist.py` — MNIST loaders and a plain baseline training loop
- `demo.py` — trains baseline vs robust and draws the comparison
