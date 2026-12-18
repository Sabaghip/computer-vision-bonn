import numpy as np
import cv2
import maxflow
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view


def extract_patches(f, p, pad):
    """All p x p patches of the H x W x 3 float array f, each written as a vector of 3*p*p numbers.

    pad=False: only patches that lie inside the image, shape (H-p+1, W-p+1, 3*p*p). Use it for the training images.
    pad=True:  the border is mirrored first, so there is one patch per pixel, shape (H, W, 3*p*p):
               the entry [i, j] is the patch centred at pixel (i, j). Use it for the test image.
    """
    if pad:
        f = cv2.copyMakeBorder(f, p // 2, p // 2, p // 2, p // 2, cv2.BORDER_REFLECT)
    w = sliding_window_view(f, (p, p), axis=(0, 1))          # shape (.., .., 3, p, p)
    w = np.moveaxis(w, 2, -1)                                # shape (.., .., p, p, 3)
    return w.reshape(w.shape[0], w.shape[1], -1)


def iou(w, mask):
    """Intersection over union of the sheep class for a boolean label image w and the boolean reference mask."""
    return (w & mask).sum() / (w | mask).sum()


def build_codebook(f, p, K, n_patches=10000):
    patches = extract_patches(f, p, pad=False)
    patches = patches.reshape(-1, patches.shape[-1]).astype(np.float32)

    rng = np.random.default_rng(0)
    idx = rng.choice(patches.shape[0], size=n_patches, replace=False)
    samples = patches[idx]

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
    _, _, centers = cv2.kmeans(samples, K, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    return centers


def likelihoods(f_test, codebook_grass, codebook_sheep, p):
    patches = extract_patches(f_test, p, pad=True).astype(np.float32)
    H, W, _ = patches.shape

    def avg_likelihood(codebook):
        total = np.zeros((H, W), dtype=np.float64)
        for mu in codebook:
            diff = patches - mu[None, None, :]
            sq_dist = np.sum(diff ** 2, axis=-1)
            total += np.exp(-sq_dist)
        return total / len(codebook)

    L0 = avg_likelihood(codebook_grass)
    L1 = avg_likelihood(codebook_sheep)
    return L0, L1


def min_cut(U0, U1, theta):
    g = maxflow.Graph[float]()
    nodeids = g.add_grid_nodes(U0.shape)

    g.add_grid_tedges(nodeids, U1, U0)   # source-cap=U1 (sheep), sink-cap=U0 (grass)
    g.add_grid_edges(nodeids, theta)      # 4-neighborhood, weight theta when labels differ

    g.maxflow()
    w = g.get_grid_segments(nodeids)      # True = sink-side = sheep
    return w


if __name__ == "__main__":
    # Colour images as float arrays of shape (H, W, 3) with values in [0, 1]. OpenCV stores the
    # channels in the order B, G, R; the order does not change any distance between patches.
    grass = cv2.imread("./images/train_grass.png").astype(np.float32) / 255
    sheep = cv2.imread("./images/train_sheep.png").astype(np.float32) / 255
    test = cv2.imread("./images/test.png").astype(np.float32) / 255
    mask = cv2.imread("./images/test_mask.png", cv2.IMREAD_GRAYSCALE) > 0

    p, K = 7, 10

    # 3.1: codebooks
    codebook_grass = build_codebook(grass, p, K)
    codebook_sheep = build_codebook(sheep, p, K)

    # 3.2: likelihoods, Pr(w_n = 1 | x_n) as a grayscale image
    L0, L1 = likelihoods(test, codebook_grass, codebook_sheep, p)
    eps = 1e-12
    posterior_sheep = L1 / (L0 + L1 + eps)

    plt.figure(figsize=(6, 5))
    plt.imshow(posterior_sheep, cmap="gray", vmin=0, vmax=1)
    plt.title("Pr(sheep | x)")
    plt.axis("off")
    plt.savefig("posterior_sheep.png", dpi=150, bbox_inches="tight")
    plt.show()

    # 3.3: unary costs from the likelihoods, MAP labellings for the given values of theta
    U0 = -np.log(L0 + eps)
    U1 = -np.log(L1 + eps)

    thetas = [0, 1, 10, 100, 1000]
    fig, axes = plt.subplots(1, len(thetas), figsize=(4 * len(thetas), 4.3))
    for ax, theta in zip(axes, thetas):
        w = min_cut(U0, U1, theta)
        score = iou(w, mask)
        print(f"theta={theta:>5}: IoU = {score:.3f}")
        ax.imshow(w, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"theta={theta}\nIoU={score:.3f}")
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("mrf_labellings.png", dpi=150)
    plt.show()
