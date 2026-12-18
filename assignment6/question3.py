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
    # TODO 3.1: draw n_patches random patches from extract_patches(f, p, pad=False) and run K-means.
    # Return the K codewords, shape (K, 3*p*p).
    ...


def likelihoods(f_test, codebook_grass, codebook_sheep, p):
    # TODO 3.2: compute the likelihoods of the patches from extract_patches(f_test, p, pad=True):
    # L0[n] = Pr(x_n | w_n = 0) (grass), L1[n] = Pr(x_n | w_n = 1) (sheep), both of shape (H, W).
    # Avoid Python loops over the pixels; a loop over the K codewords is fine.
    ...
    return L0, L1


def min_cut(U0, U1, theta):
    # U0, U1: arrays of shape (H, W) with the unary costs U_n(0) (grass) and U_n(1) (sheep).

    # TODO 3.3: Define the graph and add the pixels as nodes

    # TODO: Add the unary costs to the graph

    # TODO: Add the pairwise costs to the graph

    # TODO: Perform Maxflow optimization

    # TODO: Extract the labels (boolean array, True = sheep)
    ...
    return w


if __name__ == "__main__":
    # Colour images as float arrays of shape (H, W, 3) with values in [0, 1]. OpenCV stores the
    # channels in the order B, G, R; the order does not change any distance between patches.
    grass = cv2.imread("./images/train_grass.png").astype(np.float32) / 255
    sheep = cv2.imread("./images/train_sheep.png").astype(np.float32) / 255
    test = cv2.imread("./images/test.png").astype(np.float32) / 255
    mask = cv2.imread("./images/test_mask.png", cv2.IMREAD_GRAYSCALE) > 0

    p, K = 7, 10

    # TODO 3.1: codebooks

    # TODO 3.2: likelihoods, Pr(w_n = 1 | x_n) as a grayscale image

    # TODO 3.3: unary costs from the likelihoods, MAP labellings for the given values of theta
