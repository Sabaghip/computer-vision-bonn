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
    log_r = np.log(weights)[None, :] + log_gaussian_diag(X, means, variances)
    r = normalize_log_rows(log_r)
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

    weights = counts / I
    for k in range(K):
        means[k] = (r[:, k:k+1] * X).sum(axis=0) / counts[k]
        diff = X - means[k]
        variances[k] = (r[:, k:k+1] * diff**2).sum(axis=0) / counts[k]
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
    a = np.log(prior_sheep) + log_sheep
    b = np.log(1 - prior_sheep) + log_grass
    P = np.exp(a - np.logaddexp(a, b))
    return P


def segment_image(f, model_grass, model_sheep, prior_sheep=.5):
    H, W, d = f.shape
    X = f.reshape(-1, d)
    log_grass = score_samples(X, **model_grass)
    log_sheep = score_samples(X, **model_sheep)
    P = class_posterior(log_grass, log_sheep, prior_sheep).reshape(H, W)
    w = P > 0.5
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
    std = np.sqrt(variances)
    diff = np.abs(f[..., None] - means)          # (H, W, K)
    is_background_component = diff <= tau * std   # (H, W, K)
    is_background = is_background_component.any(axis=-1)
    return ~is_background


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
        X_grass = grass.reshape(-1, 3)
        X_sheep = sheep.reshape(-1, 3)
        idx_grass = rng.choice(len(X_grass), n_train, replace=False)
        idx_sheep = rng.choice(len(X_sheep), n_train, replace=False)
        model_grass, L_grass = fit_gmm(X_grass[idx_grass], K)
        model_sheep, L_sheep = fit_gmm(X_sheep[idx_sheep], K)


    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(L_grass, label='grass')                           
    ax.plot(L_sheep, label='sheep')
    ax.set_xlabel('EM iteration'); ax.set_ylabel('total log-likelihood')
    ax.legend(); ax.set_title('Training log-likelihood')
    fig.savefig('training_loglik.png', dpi=150, bbox_inches='tight')
    plt.show()

    fig, axes = plt.subplots(1, 2, figsize=(6, 2))
    for ax, model, name in [(axes[0], model_grass, 'grass'), (axes[1], model_sheep, 'sheep')]:
        order = np.argsort(-model['weights'])
        colors = np.clip(model['means'][order], 0, 1)
        ax.imshow(colors[None, :, :], aspect='auto')
        for i, wgt in enumerate(model['weights'][order]):
            ax.text(i, 0, f'{wgt:.2f}', ha='center', va='center', fontsize=8)
        ax.set_title(f'{name} components'); ax.set_xticks(range(K)); ax.set_yticks([])
    fig.savefig('component_colours.png', dpi=150, bbox_inches='tight')
    plt.show()

    P, w = segment_image(test, model_grass, model_sheep)
    score = iou(w, mask)
    print(f"IoU: {score:.3f}")

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, img, title in [(axes[0], test, 'test'), (axes[1], P, 'Pr(sheep|x)'),
                          (axes[2], w, f'segmentation (IoU={score:.3f})'), (axes[3], mask, 'reference mask')]:
      ax.imshow(img, cmap='gray' if img.ndim == 2 else None, vmin=0, vmax=1)
      ax.set_title(title); ax.axis('off')
    fig.savefig('segmentation.png', dpi=150, bbox_inches='tight')
    plt.show()

    errors = w != mask
    error_coords = np.argwhere(errors)
    print(f"Number of misclassified pixels: {len(error_coords)}")
    
    frames = np.stack([cv2.cvtColor(cv2.imread(f'./video/frames/b{i:05d}.bmp'),
                                   cv2.COLOR_BGR2GRAY) / 255 for i in range(248)])
    mask247 = cv2.imread('./video/hand_segmented_00247.BMP', cv2.IMREAD_GRAYSCALE) >= 128
    if use_pretrained:
        saved = np.load('./pretrained/video_models.npz')
        means, variances = saved['means'], saved['variances']
    else:
        means, variances = fit_background(frames[:200])

    # TODO 5.3: process frames 200--247 for tau=2.5 and 4.0; save the requested results.
    taus = [2.5, 4.0]
    for tau in taus:
      fg_counts = {}
      for frame_idx in [220, 244, 247]:
          fg = foreground_mask(frames[frame_idx], means, variances, tau)
          fg_counts[frame_idx] = int(fg.sum())
          plt.figure(figsize=(5, 4))
          plt.imshow(frames[frame_idx], cmap='gray')
          plt.imshow(fg, cmap='Reds', alpha=0.4)
          plt.title(f'frame {frame_idx}, tau={tau}, FG={fg.sum()}')
          plt.axis('off')
          plt.savefig(f'fg_frame{frame_idx}_tau{tau}.png', dpi=150, bbox_inches='tight')
          plt.show()

      fg_247 = foreground_mask(frames[247], means, variances, tau)
      score = iou(fg_247, mask247)
      print(f"tau={tau}: FG(220)={fg_counts[220]}, FG(247)={fg_counts[247]}, IoU(247)={score:.3f}")