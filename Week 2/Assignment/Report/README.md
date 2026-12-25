# Week 2 Report: Datasets and CNNs

All the code and outputs are in [`Week 2 Assignment.ipynb`](../Week%202%20Assignment.ipynb). The datasets were made with [`../Code/dataset creation.ipynb`](../../Code/dataset%20creation.ipynb), and the reference network was trained in [`../Code/cnn training.ipynb`](../../Code/cnn%20training.ipynb). Everything ran locally on my laptop GPU (NVIDIA RTX 2050, 4 GB).

## Part 1: Dataset generation

| set | images | seed | time to make |
|---|---|---|---|
| train | 50,000 | 1 | 1119 s (≈ 18.6 min) |
| val | 5,000 | 2 | 109 s |
| test | 5,000 | 3 | 107 s |
| realistic test (Part 5, option B) | 2,000 | 4 | 43 s |

The images are 96 x 96 pixels at 0.05 arcsec per pixel (4.8 arcsec across), with an exposure time of 2000 s. Each has 7 labels: theta_E, e1, e2, gamma1, gamma2, center_x, center_y.

**Change I made to the dataset code:** the original `make_dataset` kept every image in a Python list. On my Windows laptop that got slower and slower (from about 20 ms per image down to about 1 s per image after ~12k images). I changed it to fill a pre-sized NumPy array instead (3 lines). The seeds and the generated images are the same.

![label histograms](figures/1_label_histograms.png)

**Two features of real Hubble images that the baseline simulations don't include:**
1. **Light from the lens galaxy.** In real images, a bright elliptical galaxy sits right in the middle, on top of the arcs. The baseline has `lens_light=False`.
2. **A realistic PSF.** The real Hubble PSF has much wider wings (and diffraction structure) than the Gaussian blur used here. The notebook has a Moffat option, but it's off in the baseline.

(Others: real source galaxies are clumpy and irregular, not smooth Sersic profiles; real data also has cosmic rays, other galaxies in the field, and correlated noise from drizzling.)

![effect of each parameter](figures/1_parameter_effects.png)

e1 and gamma1 have the most similar effect (both squash the ring along the same axes), so they are partly degenerate. 14.1% of the test lenses (68% of those with theta_E > 1.8 arcsec) have their outer image outside the frame (theta_E + β > 2.4 arcsec).

## Part 2: My own network

**Architecture (`MyCNN`, 0.88 M parameters):** 7 plain 3x3 convolutions (no skip connections), each followed by BatchNorm and ReLU, with channels 16 → 32 → 32 → 64 → 64 → 128 → 128. Four of the convolutions use stride 2 instead of pooling, so the image shrinks 96 → 48 → 24 → 12 → 6. The 128 x 6 x 6 map is then **flattened** (to keep track of where things are, since the ring size is about distance from the centre), followed by Linear(4608 → 128), ReLU, Dropout(0.3) and Linear(128 → 1). It predicts only theta_E. Training: 10 epochs, AdamW, learning rate 1e-3 (constant), batch size 128, MSE loss on the scaled label, about 30 s per epoch.

| | RMS error in theta_E (test set) |
|---|---|
| **my CNN** | **0.080 arcsec** |
| always predicting the training mean | 0.406 arcsec |

![my CNN loss](figures/3_my_cnn_loss.png) ![my CNN predicted vs true](figures/3_my_cnn_pred_vs_true.png)

**Difficulties:**
- With a constant learning rate, the validation loss was quite jumpy. The best epoch was 9 (val loss 0.022, about 0.06 arcsec), but the last epoch jumped back to 0.043, and that's the model I kept. You can see this in the compressed scatter plot (small rings overestimated, big ones underestimated). A decaying learning rate, or keeping the best epoch, would fix it.
- The training loss is above the validation loss. That's because dropout is on during training and off during evaluation, not a bug.
- Normalising all 50k images at once needed too much RAM, so I did it in chunks.

**Receptive field** of the last convolution: 45 pixels for mine, 73 for the reference network. A theta_E = 2 arcsec ring is 80 pixels across, so neither covers a whole big ring with one value.

## Part 3: Reference CNN (30 epochs)

Trained in `cnn training.ipynb` (30 epochs, about 4 min per epoch, about 2 h in total). The same weights are loaded in the assignment notebook.

![ResNet loss curves](figures/4_resnet_loss.png)

![ResNet predicted vs true, all 7 parameters](figures/4_resnet_pred_vs_true.png)

| parameter | RMS error | RMS / std |
|---|---|---|
| theta_E | 0.0465 arcsec | 0.115 |
| e1 | 0.0562 | 0.376 |
| e2 | 0.0562 | 0.377 |
| gamma1 | 0.0291 | 0.583 |
| gamma2 | 0.0304 | 0.610 |
| center_x | 0.0247 arcsec | 0.859 |
| center_y | 0.0247 arcsec | 0.856 |

The network overfits: the training loss reaches 0.04, but the validation loss levels off at about 0.36 after epoch ~15 to 20.

**1. Most and least accurate.** theta_E is by far the best (ratio 0.115): the ring size is the most visible feature and changes every pixel of the arcs. The lens centre is the worst (ratio about 0.86, barely better than guessing the mean): it only moves by about ±1 pixel and, with no lens light, can only be inferred from the symmetry of the arcs. Shear (about 0.6) is worse than ellipticity (about 0.38) because its effect is small and similar to that of ellipticity.

**2. Reference vs my network on theta_E:** 0.047 vs 0.080 arcsec. The main factors are probably (1) training: 30 epochs with a OneCycle learning rate schedule and gradient clipping, against my 10 epochs at a constant learning rate (my best epoch was about 0.06 arcsec); (2) depth and size: 13 convolutions and 1.66 M parameters, made trainable by the skip connections, against 7 and 0.88 M; (3) a larger receptive field (73 vs 45 pixels); (4) multi-task learning of all 7 parameters.

## Part 4: Error analysis

![error vs brightness, theta_E and offset](figures/5_error_vs_quantities.png)

![12 worst images](figures/5_worst_12.png)

The RMS error in theta_E roughly doubles from the brightest to the faintest sources (about 0.035 → 0.065 arcsec), is flat up to theta_E ≈ 1.6 arcsec and then grows to about 0.075 arcsec with mostly negative errors (big rings underestimated), and roughly triples for source offsets above about 0.7 arcsec, where the ring has broken up into separate images.

The 12 worst images fall into two groups. **(1) Big rings with a large source offset** (true theta_E 1.9 to 2.0, predicted around 1.6). These mostly show a single compact blob or short arc, even for bright sources: the bright outer image lands at theta_E + β ≈ 2.9 arcsec, outside the 2.4 arcsec half-width of the image, so only the faint counter-image is left. From one blob the ring size simply can't be measured, so the network guesses a typical value. **(2) Very faint sources** (amplitude about 4 to 6), where I can't see the arcs by eye at all and the information is buried in the noise.

In both groups **the information is missing from the image**, so these errors aren't the network's fault. The fixes would be bigger cutouts (or a theta_E range that fits the frame), fewer hopelessly faint sources, and a network that predicts its own uncertainty. A few errors probably are partly the network's fault: two images with a faint arc at the edge got predicted *above* the true value (around 2.2 to 2.3 arcsec), and there's a general pull-down near the top of the training range (2.0 arcsec), because the network learns to stay inside the range it was trained on.

## Part 5: Experiment, option B (realistic images)

**Expected:** the errors get worse, because the network has never seen lens light or a Moffat PSF, but I thought theta_E would still be roughly right, since the arcs are still there.

**Observed:**

| parameter | original test | realistic test (lens light + Moffat) |
|---|---|---|
| theta_E | 0.0465 arcsec | **0.601 arcsec** |
| e1 | 0.0562 | 0.1177 |
| e2 | 0.0562 | 0.1206 |
| gamma1 | 0.0291 | 0.0744 |
| gamma2 | 0.0304 | 0.0742 |
| center_x | 0.0247 arcsec | 0.0443 arcsec |
| center_y | 0.0247 arcsec | 0.0409 arcsec |

![realistic images](figures/8_realistic_images.png)

It's much worse than I expected. The theta_E error is 13 times bigger, even worse than always guessing the mean (0.41 arcsec), and the predictions collapse to about 0.6 to 0.8 arcsec for almost every lens, whatever its real size.

**Explanation:** the bright lens galaxy in the middle is something the network has never seen. It probably reads the bright central light as a small, compact ring. On top of that, the per-image normalisation (dividing by the standard deviation) is now dominated by the galaxy, so the arcs become very faint compared with what the network learnt on, and the wider Moffat wings spread the galaxy light over the arcs even more. Training on images that include lens light and realistic PSFs, or subtracting the lens light first (Hezaveh et al. used ICA on two filters), should help a lot. This matters for the project, because real Hubble lenses (SLACS) always have lens light.

## Other sections of the notebook

- **Ellipticity (2.1):** for q = 0.7, φ = 1° and 179° give (e1, e2) = (0.1764, +0.0062) and (0.1764, −0.0062). The shapes are almost identical, while φ jumps by 178°, so (e1, e2) are the smooth, sensible things to train on.
- **Flip symmetry (6):** x → −x flips the signs of e2, gamma2 and center_x (and src_x, src_e2), and leaves theta_E, e1, gamma1 and center_y alone. I checked this numerically: the flipped image and the image simulated from the flipped labels agree exactly (difference 0.0), and flipping twice gives the original back.
- **Attention (7):** my implementation matches PyTorch's `scaled_dot_product_attention`. A 96 x 96 image gives 36 patches of 16 x 16 (1,296 attention weights) or 144 patches of 8 x 8 (20,736 weights). Shuffling the patches just shuffles the output (difference about 1e-6), so attention ignores position, which is why ViTs add position embeddings.
- **Reading (9):** answers on Hezaveh, Perreault Levasseur and Marshall (2017) are in the last cell of the notebook.
