# Classifier Visualization on Iris

Four Matplotlib exercises on the Iris dataset: what two classifiers actually predict on the
petal plane, what the decision boundary of a three-feature model looks like in 3D, how its
probability field fills that space, and how a saved training run unfolded epoch by epoch.

The supplied pipeline (`main.py`) loads the data, fits the models and calls the plotting
functions; the plotting code lives in `tasks.py`, and the Task #4 replay in `extension.py`.
All nine figures in `outputs/` are committed, so the results can be inspected without
running anything.

## Figures

**Task #1 - decision regions.** Same split, same axes, same colour key; only the classifier
differs. Logistic regression can only draw straight borders, the forest draws rectangles.

| Logistic regression | Random forest |
| :---: | :---: |
| <img src="outputs/logistic_regions.png" width="420"> | <img src="outputs/forest_regions.png" width="420"> |
| three straight bands | axis-aligned rectangles |

**Task #1 - per-species probabilities.** One panel per species, each with its own colorbar,
all three on a fixed 0-1 scale so the panels can be compared directly. The dashed white line
is `P = 0.5`, the border of that species' region.

![Logistic regression probabilities](outputs/logistic_probabilities.png)

![Random forest probabilities](outputs/forest_probabilities.png)

**Task #2 - the decision plane.** The plane where `P(virginica) = 0.5` for the binary model
on sepal width, petal length and petal width. It is drawn as the exact intersection polygon
of the plane with the axes box, not as a masked surface, which is why its edges are straight.

**Task #3 - the probability field.** The same model probed on a 13x13x13 grid over the
measured range of the three features, coloured by `P(virginica)` on a fixed 0-1 scale, with
the measured flowers overlaid.

| Task #2 - boundary | Task #3 - probabilities |
| :---: | :---: |
| <img src="outputs/boundary_3d.png" width="420"> | <img src="outputs/probability_3d.png" width="420"> |

**Task #4 - replay of a training run.** The 301 saved states of a softmax classifier on the
petal plane, replayed without retraining: six moments on one fixed grid, and the accuracy
history they belong to.

| Six snapshots | Training progress |
| :---: | :---: |
| <img src="outputs/learning_replay.png" width="420"> | <img src="outputs/learning_accuracy.png" width="400"> |

`outputs/learning_replay.gif` is the full replay, one frame every five epochs.

## Results

| Model | Features | Validation | Note |
| --- | --- | --- | --- |
| Logistic regression | petal length, petal width | **0.911** (41/45) | straight borders only |
| Random forest | petal length, petal width | **0.956** (43/45) | wins 2 flowers, invents empty regions |
| Logistic regression | sepal width, petal length, petal width | 0.970 in-sample (97/100) | binary, never held out |
| Replayed final state | petal length, petal width | **0.911** (41/45) | matches the saved history exactly |

The last row is the check that makes the replay trustworthy: scoring the final saved state on
the same 45 held-out flowers reproduces the last line of `data/learning_history.csv`,
confirming that the scaler and the column order `[petal length, petal width]` were restored
correctly. During replay, validation accuracy peaks at 0.956 around epoch 125 and then falls
back to 0.911 while training accuracy keeps climbing - overfitting, visible as the slow drift
of the boundary in the last frames.

Flowers #77 (versicolor, 5.0 x 1.7 cm) and #106 (virginica, 4.5 x 1.7 cm) are misclassified
by *both* models. That is a property of the data at petal width 1.7 cm, not a failure of
either classifier.

## Quick start

Python 3.10+ with numpy, matplotlib, scikit-learn and Pillow:

```bash
python -m pip install -r requirements.txt

python main.py --completed    # six core figures; exits non-zero if a TODO is left
python extension.py           # Task #4: snapshots, accuracy curve, GIF
```

Both scripts write into `outputs/`. `main.py` is used unmodified; `extension.py` needs no
training - it reads `data/learning_states.npz` and `data/learning_history.csv` and evaluates
the saved weights directly.

## Repository layout

```
main.py                 supplied pipeline: data, split, models, calls into tasks.py
tasks.py                the four plotting functions + plane/box helper + draw_frame hook
extension.py            Task #4 replay: 301 states -> snapshots, curve, animation
requirements.txt        numpy, matplotlib, scikit-learn, Pillow
data/                   saved weights (learning_states.npz) and accuracy history (csv)
outputs/                all nine generated figures
report/main.tex         report, English, pdfLaTeX
report/main-zh.tex      report, Chinese, XeLaTeX (ctexart)
report/figures/         copies of the PNGs the report includes
task-sources/           lecture pages for each task (Task-1..4.pdf)
```

## Method notes

Three decisions carry most of the figures:

- **One colour key everywhere.** setosa `#8ECAE6`, versicolor `#F4A259`, virginica `#D1495B`,
  defined once at module level. Scatter points, filled regions and contours all read from the
  same constants, so colours cannot drift between figures. Region fills use half-integer
  contour levels, so each integer label lands in the centre of its own band instead of on a
  boundary.
- **The plane is a polygon, not a surface.** A masked `plot_surface` leaves jagged edges and
  leaks outside the axes box. `_plane_box_polygon` intersects `w·x + b = 0` with the twelve
  box edges analytically and draws the resulting quadrilateral, so the boundary stays crisp at
  any viewing angle.
- **Never refit the scaler.** The saved states live in standardised coordinates, so the
  scaler fitted on the 105 training rows is reused for validation rows, probe grids and the
  replay. Refitting anywhere else would silently move the coordinate system under the weights.

`tasks.py` contains no fitting code: every function receives an already fitted model or an
already computed prediction array, so the same figure code works for a different classifier.

## Report

`report/main-zh.tex` is the submitted report (Chinese, compile with **XeLaTeX**);
`report/main.tex` is the English version (pdfLaTeX). Both reference images by file name only
and search `report/figures/`, `report/` and `../outputs/` in that order, so the PNGs can be
uploaded straight into an Overleaf project root. If a file is missing everywhere, its slot
renders as a grey placeholder naming it, so the document always compiles.

Code written for this submission is set in red, as the brief requires; code and text supplied
with the project stay black.
