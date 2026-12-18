"""
IMPORTANT NOTES: 
- Complete the TODOs (see also main method) in `question5.py`, following `Sheet06.pdf`.
- Use `matplotlib.pyplot` for figures, as in Exercise 5. Save the requested figures and calculations in your report.
- If Task 5.1 is incomplete, set `use_pretrained = True` in the main block to use the supplied fitted models. State this in your report. It does not replace the E/M implementation.
- `images/` contains the original Exercise 5 images. `video/` contains Waving Trees frames 0--247, the reference mask for frame 247. Place these folders in the same directory as this script.
"""

import numpy as np
import cv2
import matplotlib.pyplot as plt


rng = np.random.default_rng(6)


def logsumexp(a, axis=-1, keepdims=False):
    m = a.max(axis=axis, keepdims=True)
    s = m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))
    return s if keepdims else np.squeeze(s, axis=axis)


def normalize_log_rows(a):
    """Normalize log-scores over components without exponentiating large values."""
    return np.exp(a - logsumexp(a, axis=-1, keepdims=True))


def log_gaussian_diag(X, means, variances):
    """Gaussian log-densities: X (I,d), means/variances (K,d), result (I,K)."""
    delta = X[:, None, :] - means[None, :, :]
    return -.5 * (X.shape[1] * np.log(2 * np.pi) + np.log(variances).sum(axis=1)
                  + (delta ** 2 / variances).sum(axis=2))


def score_samples(X, weights, means, variances):
    """Log-density of the mixture at each observation, shape (I,)."""
    return logsumexp(np.log(weights) + log_gaussian_diag(X, means, variances), axis=1)


def expectation(X, weights, means, variances):
    # TODO 5.1: responsibilities, shape (I,K). Use log_gaussian_diag and normalize_log_rows.
    ...
    return r


def maximization(X, r, variance_floor=1e-4):
    # X: (I,d), r: (I,K). Return weights (K,), means (K,d), variances (K,d).
    I, d = X.shape
    K = r.shape[1]
    counts = r.sum(axis=0)
    if np.any(counts == 0):
        raise ValueError("Empty component")
    weights = np.empty(K)
    means = np.empty((K, d))
    variances = np.empty((K, d))

    # TODO 5.1: update the mixture weights.
    ...
    for k in range(K):
        # TODO 5.1: update the mean and diagonal variance of component k.
        ...
    return weights, means, np.maximum(variances, variance_floor)


def fit_gmm(X, K, n_iter=50, initial=None):
    """Return a model dict and its log-likelihood history, including initialization."""
    if initial is None:
        weights = np.full(K, 1 / K)
        means = X[rng.choice(len(X), K, replace=False)].copy()
        variances = np.tile(np.maximum(X.var(axis=0), 1e-4), (K, 1))
    else:
        weights, means, variances = initial
    history = [score_samples(X, weights, means, variances).sum()]
    for _ in range(n_iter):
        r = expectation(X, weights, means, variances)
        weights, means, variances = maximization(X, r)
        history.append(score_samples(X, weights, means, variances).sum())
    return dict(weights=weights, means=means, variances=variances), np.array(history)


def class_posterior(log_grass, log_sheep, prior_sheep=.5):
    # TODO 5.2: P(sheep | x) from the two class log-likelihoods and the class prior.
    ...
    return P


def segment_image(f, model_grass, model_sheep, prior_sheep=.5):
    # TODO 5.2: evaluate the models at all pixels of f, shape (H,W,3).
    # Return the sheep posterior P (H,W) and boolean mask w (True = sheep).
    ...
    return P, w


def iou(w, mask):
    """Intersection over union for boolean foreground masks."""
    union = (w | mask).sum()
    return (w & mask).sum() / union if union else 1.


def fit_background(frames):
    """Fit a two-component GMM to each pixel's grayscale training sequence."""
    T, H, W = frames.shape
    means = np.empty((H, W, 2))
    variances = np.empty_like(means)
    for y in range(H):
        for x in range(W):
            X = frames[:, y, x].reshape(T, 1)
            initial = (np.full(2, .5), np.quantile(X, [.25, .75])[:, None],
                       np.full((2, 1), max(X.var(), 1e-4)))
            model, _ = fit_gmm(X, 2, n_iter=20, initial=initial)
            means[y, x] = model['means'][:, 0]
            variances[y, x] = model['variances'][:, 0]
    return means, variances


def foreground_mask(f, means, variances, tau):
    # TODO 5.3: foreground mask for grayscale frame f (H,W).
    # means and variances have shape (H,W,K). Use the matching rule in the exercise sheet.
    ...
    return w


if __name__ == "__main__":
    # RGB float images in [0,1].
    grass = cv2.imread('./images/train_grass.png')[:, :, ::-1].astype(float) / 255
    sheep = cv2.imread('./images/train_sheep.png')[:, :, ::-1].astype(float) / 255
    test = cv2.imread('./images/test.png')[:, :, ::-1].astype(float) / 255
    mask = cv2.imread('./images/test_mask.png', cv2.IMREAD_GRAYSCALE) > 0

    K, n_train = 3, 10000
    use_pretrained = False
    if use_pretrained:
        saved = np.load('./pretrained/image_models.npz')
        model_grass = {key: saved['grass_' + key] for key in ('weights', 'means', 'variances')}
        model_sheep = {key: saved['sheep_' + key] for key in ('weights', 'means', 'variances')}
        L_grass, L_sheep = saved['grass_history'], saved['sheep_history']
    else:
        # TODO 5.1: sample n_train pixels per class and fit model_grass and model_sheep.
        ...

    # TODO 5.1: plot the likelihood histories and show component colours and weights.

    # TODO 5.2: segment the test image, show the posterior and mask, and compute IoU. 

    # TODO 5.2: inspect a misclassified pixel in a failed region, explain the
    # prediction, and discuss a model limitation and possible improvement (can be done in report).

    frames = np.stack([cv2.cvtColor(cv2.imread(f'./video/frames/b{i:05d}.bmp'),
                                   cv2.COLOR_BGR2GRAY) / 255 for i in range(248)])
    mask247 = cv2.imread('./video/hand_segmented_00247.BMP', cv2.IMREAD_GRAYSCALE) >= 128
    if use_pretrained:
        saved = np.load('./pretrained/video_models.npz')
        means, variances = saved['means'], saved['variances']
    else:
        means, variances = fit_background(frames[:200])

    # TODO 5.3: process frames 200--247 for tau=2.5 and 4.0; save the requested results.
