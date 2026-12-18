# Computer Vision — MA-INF 2201 (University of Bonn)

Coursework and exercise solutions for **MA-INF 2201 Computer Vision**, taught at the
**University of Bonn**. Maintained by **Mohamadhosein (Parsa) Sabaghi**, a student in the
course, as a running record of each exercise sheet across the semester.

> **For readers (human or AI) new to this repo:** this is a university assignment
> repository, not a production codebase. Each `assignmentN/` folder is one graded exercise
> sheet, containing the sheet's PDF and my implementation (written into the course's starter
> template file). Code is written to satisfy each sheet's constraints (only the packages
> listed in the template, Python 3.12, OpenCV 5.0.0, NumPy 2.3.3, Linux).

## About this repository

Computer Vision is a broad field spanning image formation, low-level pixel operations,
feature extraction, geometric vision, and learning-based methods. This repository tracks my
progression through that material one exercise sheet at a time. The table below is kept up
to date as new sheets are added — it doubles as an index of which CV topics are covered
where, so anyone skimming the repo (or an LLM asked about it) can see at a glance what's
been implemented.

## Assignments

| Sheet | Folder | Topic | Core CV Concepts | Status |
|---|---|---|---|---|
| 0 | [`assignment1/`](assignment1/) | Introduction to OpenCV | Image I/O & display, RGB→HSV color space, pixel-wise transforms (loop vs. vectorized, with timing comparison), ROI patch extraction/placement, grayscale thresholding & masking, `copyMakeBorder` + drawing primitives (circles, text) | ✅ Complete |
| 1 | [`assignment2/`](assignment2/) | Denoising, Convolution Theory, Integral Images, Histogram Equalization | Image denoising (Gaussian/median/bilateral filters, from-scratch vs. `cv2`, PSNR-based parameter optimization), Gaussian convolution theory, integral images for fast region sums (complexity analysis), histogram/CDF computation & histogram equalization from scratch | ✅ Complete |
| 2 | [`assignment3/`](assignment3/) | Fourier Analysis, Image Pyramids, Canny Edge Detection, Chamfer Distance | Parseval's theorem proof, DFT magnitude/phase decomposition & reconstruction, spatial vs. frequency-domain filtering via the convolution theorem (`numpy.fft`), Gaussian/Laplacian pyramids & aliasing, from-scratch Canny edge detector (gradient, non-max suppression, hysteresis) vs. `cv2.Canny`, Chamfer 5-7-11 distance transform vs. `cv2.distanceTransform` | ✅ Complete |
| 3 | [`assignment4/`](assignment4/) | Hough Transform for Lines and Circles | From-scratch Hough accumulator for line detection (normal/polar line representation, θ-range ambiguity), Hough-based roll correction via `cv2.Canny` + `cv2.getRotationMatrix2D`/`cv2.warpAffine`, Hough circle detection via a 3D (x, y, radius) accumulator | ✅ Complete |
| 4 | [`assignment5/`](assignment5/) | Clustering: k-means and Spectral Clustering | Proof of k-means convergence, from-scratch k-means for texture segmentation (texton filter-bank histograms, mean-IoU scoring), from-scratch spectral clustering via the normalized-cut Laplacian (`np.linalg.eigh`, similarity graphs, circles/moons datasets) | ✅ Complete |
| 5 | [`assignment6/`](assignment6/) | Graph Cuts: Energy Minimization (MRFs) | Submodularity & metric proofs for pairwise MRF costs, alpha-expansion graph construction & min-cut by hand, binary MRF sheep/grass segmentation via codebook likelihoods + `PyMaxflow` min-cut (unary/pairwise energy, θ sweep) | ✅ Complete |
| 6 | [`assignment7/`](assignment7/) | Gaussian Mixture Models & EM | E-step/M-step derivations (responsibilities, ML updates, EM lower-bound monotonicity), GMM parameter counting under covariance assumptions, from-scratch EM for RGB sheep/grass color models, GMM-based image segmentation, per-pixel GMM video background subtraction (Waving Trees sequence) | ✅ Complete |
| 7 | [`assignment8/`](assignment8/) | Kalman Filtering | Bayesian derivation of the posterior state estimate, Kalman gain, and posterior covariance; Kalman filter implementation for a constant-acceleration 2D motion model (predict/correct), fixed-lag smoothing | In progress |
| 8 | [`assignment9/`](assignment9/) | Mini-Project (open-ended) | Interactive application of the student's choosing, required to use at least one lecture CV technique; implementation + demo video + presentation (no fixed template — topic/approach TBD) | In progress |

<!--
When adding a new assignment:
1. Create `assignmentN/` with the sheet PDF, template, and your solution code.
2. Add a row to the table above (sheet number, folder, topic, concepts, status).
3. If the sheet introduces a new major CV area (e.g. feature detection, stereo,
   segmentation, deep learning), consider adding it under "Topics Covered" below.
-->

## Topics Covered So Far

- **Image fundamentals:** reading/writing images, color space conversions, pixel-level
  manipulation
- **Performance:** vectorized NumPy operations vs. explicit pixel loops; integral images for
  O(1) region-sum queries vs. O(n) direct summation
- **Filtering & denoising:** Gaussian, median, and bilateral filters implemented from scratch
  and compared against `cv2` built-ins, with PSNR-driven parameter optimization
- **Convolution theory:** composability of Gaussian kernels, separable-filter cost analysis
- **Histogram-based methods:** histogram/CDF estimation and histogram equalization implemented
  from scratch, validated against `cv2.equalizeHist`
- **Frequency domain:** DFT magnitude/phase decomposition, Parseval's theorem, spatial vs.
  frequency-domain filtering via the convolution theorem (`numpy.fft`, linear vs. circular
  convolution)
- **Multi-scale representations:** Gaussian/Laplacian image pyramids, aliasing from
  downsampling without pre-filtering, coarse-to-fine reconstruction
- **Edge & feature detection:** Canny edge detector built from scratch (gradient, non-maximum
  suppression, hysteresis thresholding), evaluated against `cv2.Canny` via F1-score/MAD
- **Shape matching primitives:** Chamfer 5-7-11 distance transform, directional Chamfer distance
  between binary edge maps
- **Hough transform / parametric shape detection:** line detection via a polar-coordinate
  accumulator, roll/skew correction from detected lines, circle detection via a 3D
  (center, radius) accumulator
- **Clustering / unsupervised segmentation:** k-means (convergence proof, from-scratch
  implementation, multi-restart best-of-N), texton-histogram texture features, spectral
  clustering via the normalized-cut graph Laplacian
- **Energy minimization / graph cuts:** pairwise MRF cost properties (submodularity,
  metric), alpha-expansion, binary segmentation as a min-cut/max-flow problem (`PyMaxflow`)
- **Probabilistic models & EM:** Gaussian Mixture Models, E-step/M-step derivations and the
  EM lower-bound argument, from-scratch EM fitting, GMM-based color segmentation, per-pixel
  GMM background subtraction for video
- **Bayesian state estimation:** Kalman filter derivation (posterior update, Kalman gain,
  posterior covariance) and implementation (predict/correct cycle, fixed-lag smoothing)

*(This list grows as later sheets are added — see the table above for the authoritative,
per-sheet breakdown.)*

## Tech Stack

- **Language:** Python 3.12
- **Core libraries:** OpenCV 5.0.0, NumPy 2.3.3, matplotlib, scikit-image, SciPy, PyMaxflow
- **Platform:** Linux
- Each sheet restricts usage to only the packages listed in its own template. `requirements.txt`
  is the union of everything used across sheets so far — an individual sheet may only use a
  subset of it (e.g. Sheet 0 only needs OpenCV + NumPy; `scikit-image` is used solely for PSNR
  in Sheet 1; `PyMaxflow` is used solely for Sheet 5's min-cut segmentation). Sheet 4 is a
  notable exception: it's NumPy/SciPy/Matplotlib only, with **no OpenCV at all** (and
  recommends Python ≥3.9, looser than earlier sheets' strict 3.12 pin — our shared venv's
  3.12 still satisfies it).

## Repository Structure

```
assignments/
├── README.md              # this file
├── .gitignore
├── requirements.txt        # pinned deps shared by all sheets
├── assignment1/            # Sheet 0 — Introduction to OpenCV
│   ├── CV1_sheet_0.pdf      # original exercise sheet
│   ├── Sheet00_template.py  # my solution (written into the staff-provided template)
│   ├── bonn.jpeg             # sample image used by the exercises
│   └── README                # group members for this sheet
├── assignment2/            # Sheet 1 — Denoising, Convolution, Integral Images, Histograms
│   ├── Sheet01.pdf          # original exercise sheet
│   ├── q1_template.py       # Q1: denoising filters + PSNR optimization
│   ├── q3_template.py       # Q3: integral images
│   ├── q4_template.py       # Q4: histogram equalization
│   ├── bonn.jpg, bonn_noisy.jpg, bonn_lowcontrast.png  # sample images
│   ├── answers.tex          # Q2 proof + all discussion sections (LaTeX source)
│   └── answers.pdf           # compiled written answers (Q2 proof, 1.4/3.4/4.3/4.4 discussion)
├── assignment3/            # Sheet 2 — Fourier Analysis, Pyramids, Canny, Chamfer Distance
│   ├── CV1_sheet_2.pdf      # original exercise sheet
│   ├── template1.tex        # Q1: Parseval's theorem proof (source)
│   ├── template1.pdf         # Q1: compiled proof
│   ├── template2.py         # Q2: Fourier magnitude/phase, spatial vs. frequency filtering
│   ├── template3.py         # Q3: Gaussian & Laplacian pyramids
│   ├── template4.py         # Q4: Canny edge detector from scratch
│   ├── template5.py         # Q5: Chamfer 5-7-11 distance transform
│   ├── report.tex           # discussion/explanation sections for Q2-Q5 (LaTeX source)
│   ├── report.pdf            # compiled report (Q1 proof is separate: template1.pdf)
│   ├── data/                 # sample images (1.png, 2.png, kitty.png, uni-bonn.jpg, chequerboard.jpg, stripes.png)
│   ├── results/               # figures saved by each template script (per-exercise subfolders)
│   └── README.md             # group members for this sheet
├── assignment4/            # Sheet 3 — Hough Transform for Lines and Circles
│   ├── CV1_sheet_3.pdf      # original exercise sheet
│   ├── q1_template.py       # Q1: Hough line accumulator + line detection
│   ├── q2_template.py       # Q2: roll correction via Hough lines (imports q1_template)
│   ├── q3_template.py       # Q3: Hough circle detection
│   ├── answers.tex           # written explanations for Q1-Q3 (LaTeX source)
│   ├── answers.pdf            # compiled written answers
│   └── data/                 # sample images (control.png, parallel.jpg, coins.jpg)
├── assignment5/            # Sheet 4 — Clustering: k-means and Spectral Clustering
│   ├── Sheet04.pdf          # original exercise sheet (Ex1 proof + Ex2/Ex3 code)
│   ├── answers.tex           # Ex1 proof + Ex2/Ex3 numbers & discussion (LaTeX source)
│   ├── answers.pdf            # compiled written answers
│   └── code/                 # course-provided code folder (run scripts from here)
│       ├── ex2_texture_kmeans.py    # Ex2: from-scratch k-means, texton histograms
│       ├── ex3_spectral_clustering.py  # Ex3: spectral clustering (imports ex2's k-means)
│       ├── requirements.txt           # course-provided (numpy/scipy/matplotlib only)
│       ├── data/                       # mosaic.npy, mosaic_labels.npy (texture task)
│       └── results/                     # figures + results.txt saved by ex2/ex3 (per sheet's own convention)
├── assignment6/            # Sheet 5 — Graph Cuts / Energy Minimization (MRFs)
│   ├── Sheet05.pdf          # original exercise sheet (Q1/Q2 theory + Q3 code)
│   ├── question3.py         # Q3: binary MRF sheep/grass segmentation via PyMaxflow
│   ├── answers.tex           # Q1/Q2 proofs + Q3 results & discussion (LaTeX source)
│   ├── answers.pdf            # compiled report (Q2's graph/cut is an embedded hand-drawn image)
│   ├── 2.jpg                  # hand-drawn alpha-expansion graph + cut (Q2), embedded in answers.pdf
│   ├── posterior_sheep.png     # Pr(sheep | x) figure (Q3.2)
│   ├── mrf_labellings.png      # MAP labellings for each theta (Q3.3)
│   └── images/                # train_grass.png, train_sheep.png, test.png, test_mask.png
├── assignment7/            # Sheet 6 — Gaussian Mixture Models & EM
│   ├── Sheet06.pdf          # original exercise sheet (Q1-4 theory + Q5 code)
│   ├── question5.py         # Q5: EM for GMMs, image segmentation, video background subtraction
│   ├── answers.tex           # Q1-4 proofs + Q5 results & discussion (LaTeX source)
│   ├── answers.pdf            # compiled report
│   ├── *.png                   # training curves, component colours, segmentation, foreground masks
│   ├── images/                # same sheep/grass/test images as Sheet 5
│   ├── video/                 # Waving Trees frames 0-247 (background subtraction task)
│   └── pretrained/             # fallback fitted GMMs (image_models.npz, video_models.npz)
├── assignment8/            # Sheet 7 — Kalman Filtering
│   ├── Sheet07.pdf          # original exercise sheet (Q1 theory + Q2 code)
│   ├── solution.py           # Q2: Kalman filter + fixed-lag smoothing
│   └── data/                   # observations.npy (noisy 2D position measurements)
├── assignment9/            # Sheet 8 — Mini-Project (open-ended, due 27.01.2027)
│   └── Sheet08_miniprojects.pdf   # project brief; no fixed template/code
└── assignmentN/             # future sheets, added as the semester progresses
```

## Setup

A single virtual environment at the repo root is shared across all assignment sheets.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

This installs `numpy==2.3.3` and `opencv-python==5.0.0.93` (matching OpenCV 5.0.0 / Python
3.12, Sheet 0's strict requirement) plus `matplotlib`, `scikit-image`, `scipy`, and
`PyMaxflow` for later sheets.

## Running the Code

Each assignment folder is self-contained. With the venv above activated, from inside a given
`assignmentN/` folder, run the relevant script directly, e.g.:

```bash
python Sheet00_template.py     # assignment1
python q1_template.py          # assignment2, Question 1 (also q3_template.py, q4_template.py)
python template2.py            # assignment3, Question 2 (also template3/4/5.py)
python q1_template.py          # assignment4, Question 1 (also q2_template.py, q3_template.py)
cd assignment5/code && python ex2_texture_kmeans.py   # assignment5 (must run from code/; also ex3_spectral_clustering.py)
python question3.py            # assignment6, Question 3
python question5.py            # assignment7, Question 5
python solution.py              # assignment8, Question 2
```

Sheets with theory/discussion questions (e.g. Sheet 1's Question 2 proof, Sheet 2's Question 1
Parseval's theorem proof) are written up separately as LaTeX, compiled with a local TeX
distribution (not part of the Python venv):

```bash
cd assignment2 && pdflatex answers.tex     # Sheet 1 write-up
cd assignment3 && pdflatex template1.tex   # Sheet 2, Question 1 proof
cd assignment3 && pdflatex report.tex      # Sheet 2, Questions 2-5 discussion sections
cd assignment4 && pdflatex answers.tex     # Sheet 3 write-up (Questions 1-3)
cd assignment5 && pdflatex answers.tex     # Sheet 4 write-up (Exercises 1-3)
cd assignment6 && pdflatex answers.tex     # Sheet 5 write-up (Questions 1-3)
cd assignment7 && pdflatex answers.tex     # Sheet 6 write-up (Questions 1-5)
rm -f *.aux *.log *.out   # drop build artifacts, keep .tex and .pdf
```

## Academic Integrity

Per course policy, all submitted code must be original and understood by the author. This
repository reflects my own work (or joint work with my assigned teammate, where the course
permits group submission) — it is a personal record of coursework, not a reference to copy
from.
