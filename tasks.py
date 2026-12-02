"""Complete the four original visualization tasks. Keep plotting separate from fitting.

Conventions used throughout this module
---------------------------------------
* Task #1 works on the **petal plane**: ``x`` is petal length ``x3`` (cm),
  ``y`` is petal width ``x4`` (cm).  Both axes share the same units, and the
  supplied grid covers 0.6-7.3 cm by -0.1-2.8 cm.
* Tasks #2-#3 work in the **three-feature space** sepal width ``x2``,
  petal length ``x3`` and petal width ``x4`` (all cm).  The supplied binary
  model is fitted in raw units, so its coefficients can be used directly.
* Class colours are fixed by species index (0 setosa, 1 versicolor,
  2 virginica) so that every figure in the report can be read with the same
  colour key.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# --------------------------------------------------------------------------- #
# Shared style: one colour per species, used identically by every figure.
# --------------------------------------------------------------------------- #
SPECIES = ("setosa", "versicolor", "virginica")
SPECIES_RGB = ("#8ecae6", "#f4a259", "#d1495b")      # sky blue / sand / brick
SPECIES_CMAP = ListedColormap(list(SPECIES_RGB))
PROB_CMAP = "viridis"                                # perceptually ordered, 0..1


def _species_handles(y, class_names=SPECIES):
    """Legend handles that report how many flowers of each species are shown."""
    return [
        Line2D([], [], marker="o", linestyle="none", markersize=6,
               markerfacecolor=SPECIES_RGB[k], markeredgecolor="k",
               markeredgewidth=0.5,
               label=f"{class_names[k]} (n={int((y == k).sum())})")
        for k in range(len(class_names))
        if (y == k).any()
    ]


def _plane_box_polygon(w, b, lo, hi):
    """Ordered vertices of the plane ``w . x + b = 0`` clipped to an axis box.

    Walking the 12 box edges and interpolating every sign change of
    ``w . x + b`` gives the polygon where the plane leaves the box.  Drawing
    that polygon instead of a masked surface keeps the visible edges straight
    and stops the plane from poking out of the axes.
    """
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    w = np.asarray(w, float)

    corners = [np.array([a, c, d], float)
               for a in (lo[0], hi[0])
               for c in (lo[1], hi[1])
               for d in (lo[2], hi[2])]
    hits = []
    for i, p in enumerate(corners):
        for q in corners[i + 1:]:
            # only the 12 box edges differ in exactly one coordinate
            if int((p != q).sum()) != 1:
                continue
            fp, fq = w @ p + b, w @ q + b
            if fp * fq > 0:                       # both sides, no crossing
                continue
            if fp == 0:
                hits.append(p)
            elif fq == 0:
                hits.append(q)
            else:
                hits.append(p + (fp / (fp - fq)) * (q - p))

    if len(hits) < 3:
        return np.empty((0, 3))                   # plane misses the box

    pts = np.unique(np.round(np.array(hits), 9), axis=0)
    if len(pts) < 3:
        return np.empty((0, 3))

    # Order the vertices counter-clockwise in the plane's own basis.
    normal = w / np.linalg.norm(w)
    u = np.cross(normal, [0.0, 0.0, 1.0])
    if np.linalg.norm(u) < 1e-8:
        u = np.cross(normal, [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    centre = pts.mean(axis=0)
    rel = pts - centre
    order = np.argsort(np.arctan2(rel @ v, rel @ u))
    return pts[order]


# Task #1, slides 43-46 - 2D decision regions
def plot_regions(ax, xx, yy, region, X, y, class_names=SPECIES):
    """Predicted class regions (fill) against the measured flowers (dots).

    ``region`` holds the *predicted* label at every grid point, ``X``/``y``
    the measured petal length/width and species.  Filling and points share one
    colour map, so a dot sitting in a differently coloured band is exactly a
    training error of that classifier.
    """
    n_classes = len(class_names)

    # 1) Predicted regions.  Half-integer levels centre one colour band on each
    #    integer label, which keeps the fill flush with the decision borders.
    ax.contourf(
        xx, yy, region,
        levels=np.arange(n_classes + 1) - 0.5,
        cmap=SPECIES_CMAP,
        alpha=0.55,
        antialiased=True,
    )

    # 2) Decision borders as thin white lines (helps when bands share a hue).
    if n_classes > 1:
        ax.contour(
            xx, yy, region,
            levels=np.arange(1, n_classes) - 0.5,
            colors="w", linewidths=1.2, alpha=0.9,
        )

    # 3) Measured flowers on top.  vmin/vmax are pinned to the band centres so
    #    the same species keeps the same colour in fill and dots.
    ax.scatter(
        X[:, 0], X[:, 1],
        c=y, cmap=SPECIES_CMAP, vmin=-0.5, vmax=n_classes - 0.5,
        s=30, edgecolors="k", linewidths=0.6, zorder=3,
    )

    # 4) Axes in centimetres, as supplied by the pipeline.
    ax.set_xlabel(r"Petal length $x_3$ (cm)")
    ax.set_ylabel(r"Petal width $x_4$ (cm)")
    ax.set_title("Predicted regions (fill) vs. observed species (dots)",
                 fontsize=11)
    ax.set_xlim(xx.min(), xx.max())
    ax.set_ylim(yy.min(), yy.max())
    ax.legend(handles=_species_handles(y, class_names),
              loc="upper left", fontsize=8, framealpha=0.9, borderpad=0.5)


# Task #1, slides 47-49 - probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names=SPECIES):
    """One probability panel per species on a shared, fixed 0-1 scale.

    ``probabilities`` has shape (ny, nx, n_classes) and must already be ordered
    like ``class_names`` (the pipeline reshapes ``predict_proba`` in the
    model's ``classes_`` order).
    """
    axes = np.atleast_1d(axes)

    # 41 levels give a smooth ramp while every panel keeps the same 0..1 bins,
    # which is what makes the three panels comparable to each other.
    levels = np.linspace(0.0, 1.0, 41)

    for k, ax in enumerate(axes):
        prob_k = probabilities[..., k]

        cf = ax.contourf(
            xx, yy, prob_k,
            levels=levels, vmin=0.0, vmax=1.0,
            cmap=PROB_CMAP,
        )

        # The 0.5 contour is the border between "this species wins" and not.
        ax.contour(xx, yy, prob_k, levels=[0.5],
                   colors="w", linewidths=0.9, linestyles="--")

        cbar = ax.figure.colorbar(cf, ax=ax, ticks=np.linspace(0, 1, 5))
        cbar.set_label(f"P({class_names[k]})", fontsize=9)
        cbar.ax.tick_params(labelsize=8)

        ax.set_xlabel(r"Petal length $x_3$ (cm)", fontsize=9)
        ax.set_ylabel(r"Petal width $x_4$ (cm)", fontsize=9)
        ax.set_title(f"P({class_names[k]})", fontsize=11)
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())
        ax.tick_params(labelsize=8)

    axes[0].figure.suptitle(
        "Class probabilities on the petal plane  "
        "(shared 0-1 scale, dashed line = 0.5)",
        fontsize=12,
    )


# Task #2, slides 50-52 - binary decision plane
def plot_boundary_3d(ax, model, X, y, class_names=("versicolor", "virginica")):
    """Measured flowers plus the plane where ``P(virginica) = 0.5``.

    The plane is ``w . x + b = 0`` of the fitted logistic model.  With
    ``w = (w2, w3, w4)`` we solve for petal width,
    ``x4 = -(w2*x2 + w3*x3 + b) / w4``, which is valid because ``w4 != 0``.
    """
    colours = SPECIES_RGB[1:]                      # versicolor, virginica
    handles = []
    for k, name in enumerate(class_names):
        mask = y == model.classes_[k]
        ax.scatter(
            X[mask, 0], X[mask, 1], X[mask, 2],
            color=colours[k], edgecolors="k", linewidths=0.4, s=26,
            depthshade=False,
        )
        handles.append(Line2D([], [], marker="o", linestyle="none",
                              markersize=6, markerfacecolor=colours[k],
                              markeredgecolor="k", markeredgewidth=0.4,
                              label=f"{name} (n={int(mask.sum())})"))

    w = model.coef_.ravel()                        # (3,) raw feature units
    b = float(model.intercept_.ravel()[0])
    if abs(w[2]) < 1e-8:
        raise ValueError("w4 is ~0: the plane is parallel to the x4 axis; "
                         "solve for x2 or x3 instead.")

    # Grid slightly wider than the data so the plane is visibly cut by the box.
    x2 = np.linspace(X[:, 0].min() - 0.05, X[:, 0].max() + 0.05, 200)
    x3 = np.linspace(X[:, 1].min() - 0.10, X[:, 1].max() + 0.10, 200)
    zlo, zhi = X[:, 2].min() - 0.15, X[:, 2].max() + 0.15

    # Exact plane/box intersection: a crisp polygon instead of a masked surface.
    poly = _plane_box_polygon(w, b, (x2[0], x3[0], zlo), (x2[-1], x3[-1], zhi))
    if len(poly) >= 3:
        ax.add_collection3d(Poly3DCollection(
            [poly], facecolor="#8d99ae", edgecolor="#4a4e69",
            linewidth=0.8, alpha=0.40,
        ))

    ax.set_xlabel(r"Sepal width $x_2$ (cm)", fontsize=9)
    ax.set_ylabel(r"Petal length $x_3$ (cm)", fontsize=9)
    ax.set_zlabel(r"Petal width $x_4$ (cm)", fontsize=9)
    ax.set_title("Decision plane where P(virginica) = 0.5", fontsize=12)
    ax.set_xlim(x2.min(), x2.max())
    ax.set_ylim(x3.min(), x3.max())
    ax.set_zlim(zlo, zhi)
    ax.tick_params(labelsize=7)
    ax.view_init(elev=16, azim=-64)

    equation = (f"$w\\cdot x+b=0$:  {w[0]:+.3f}$\\,x_2$ {w[1]:+.3f}$\\,x_3$ "
                f"{w[2]:+.3f}$\\,x_4$ {b:+.3f} $=0$")
    ax.text2D(0.0, 0.99, equation, transform=ax.transAxes, fontsize=8,
              va="top",
              bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7",
                        alpha=0.9))
    ax.legend(handles=handles, loc="upper right", fontsize=8, framealpha=0.9)


# Task #3, slide 53 - probabilities in 3D
def plot_probability_3d(ax, model, X, y, n=13):
    """P(virginica) over a 3D probe grid, fixed 0-1 colour scale.

    Every probe is a *chosen model input*: the grid spans the measured ranges
    of sepal width, petal length and petal width, and is fed to the model in
    raw units because that is how the binary classifier was fitted.
    ``model.classes_`` is ``[1, 2]``, so column 1 of ``predict_proba`` is
    virginica.
    """
    x2 = np.linspace(X[:, 0].min(), X[:, 0].max(), n)
    x3 = np.linspace(X[:, 1].min(), X[:, 1].max(), n)
    x4 = np.linspace(X[:, 2].min(), X[:, 2].max(), n)
    X2, X3, X4 = np.meshgrid(x2, x3, x4, indexing="ij")

    grid = np.column_stack([X2.ravel(), X3.ravel(), X4.ravel()])
    proba = model.predict_proba(grid)              # (M, 2)
    p_virg = proba[:, 1].reshape(X2.shape)         # classes_ = [1, 2]

    sc = ax.scatter(
        X2.ravel(), X3.ravel(), X4.ravel(),
        c=p_virg.ravel(), cmap=PROB_CMAP, vmin=0.0, vmax=1.0,
        s=9, alpha=0.55, depthshade=False,
    )

    # Measured flowers as small dark dots: they show where the probes matter.
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c="k", s=12, alpha=0.85,
               depthshade=False)

    cbar = ax.figure.colorbar(sc, ax=ax, shrink=0.55, pad=0.09,
                              ticks=np.linspace(0, 1, 5))
    cbar.set_label("P(virginica)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    ax.set_xlabel(r"Sepal width $x_2$ (cm)", fontsize=9)
    ax.set_ylabel(r"Petal length $x_3$ (cm)", fontsize=9)
    ax.set_zlabel(r"Petal width $x_4$ (cm)", fontsize=9)
    ax.set_title(f"P(virginica) on a {n}x{n}x{n} probe grid "
                 "(fixed 0-1 scale; dots = measured flowers)", fontsize=11)
    ax.tick_params(labelsize=7)
    ax.view_init(elev=20, azim=-58)


# Task #4, slides 54-57 - optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y, class_names=SPECIES,
               standardised=True, title=None, show_legend=False):
    """Draw one frame of the saved-state replay (see ``extension.py``).

    Parameters
    ----------
    state : dict with keys ``"W"`` (2, 3) and ``"b"`` (3,)
        Weights and biases of a softmax classifier on the petal plane, taken
        row by row from ``data/learning_states.npz``.
    grid : (M, 2) array
        Probe coordinates in the *same* units as ``state`` (standardised petal
        length and petal width), already ordered as ``[x3, x4]``.
    shape : tuple (ny, nx)
        Shape used to fold the flattened probabilities back into a plane.
    X, y : arrays
        Measured flowers in the same units as ``grid``.
    standardised : bool
        Only controls the axis labels: the saved states live in standardised
        units, so the axes are in standard deviations of the training split.

    The function never trains anything - it only evaluates one saved (W, b)
    pair, which is the point of the extension: the same classifier at
    different moments of its training run.
    """
    W = np.asarray(state["W"], dtype=float)        # (2, 3)
    b = np.asarray(state["b"], dtype=float)        # (3,)

    logits = grid @ W + b                          # (M, 3)
    logits -= logits.max(axis=1, keepdims=True)    # numerical stability
    prob = np.exp(logits)
    prob /= prob.sum(axis=1, keepdims=True)
    region = prob.argmax(axis=1).reshape(shape)

    xx = grid[:, 0].reshape(shape)
    yy = grid[:, 1].reshape(shape)

    ax.contourf(xx, yy, region,
                levels=np.arange(len(class_names) + 1) - 0.5,
                cmap=SPECIES_CMAP, alpha=0.55, antialiased=True)
    ax.contour(xx, yy, region, levels=np.arange(1, len(class_names)) - 0.5,
               colors="w", linewidths=1.0, alpha=0.9)
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=SPECIES_CMAP,
               vmin=-0.5, vmax=len(class_names) - 0.5,
               s=16, edgecolors="k", linewidths=0.4, zorder=3)

    if standardised:
        ax.set_xlabel(r"Petal length $x_3$ (standardised)", fontsize=8)
        ax.set_ylabel(r"Petal width $x_4$ (standardised)", fontsize=8)
    else:
        ax.set_xlabel(r"Petal length $x_3$ (cm)", fontsize=8)
        ax.set_ylabel(r"Petal width $x_4$ (cm)", fontsize=8)
    ax.tick_params(labelsize=7)
    if title:
        ax.set_title(title, fontsize=9)
    if show_legend:
        ax.legend(handles=_species_handles(y, class_names),
                  loc="upper left", fontsize=7, framealpha=0.9)
