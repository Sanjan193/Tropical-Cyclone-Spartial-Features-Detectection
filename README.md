 <div align="center">

# 🌀 Tropical Cyclone Spatial Features Detection

**Deep Learning on Satellite Imagery with PyTorch and MobileNetV3**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?logo=googlecolab&logoColor=white)
![Status](https://img.shields.io/badge/status-experimental-yellow)

[Dataset](#-dataset) • [Model](#-model) • [Results](#-results) • [How to Run](#-how-to-run) • [Limitations](#️-limitations-and-next-steps)

</div>

---

Estimating tropical cyclone properties from a single infrared satellite image using transfer learning with MobileNetV3-Large in PyTorch.

> **Status:** Experimental. The pipeline runs end to end, but the model's predictive accuracy still needs improvement (see [Limitations and Next Steps](#️-limitations-and-next-steps)).

## 🎯 What It Predicts

| Output | Meaning |
|---|---|
| `lon`, `lat` | Storm centre position |
| `Vmax` | Maximum sustained wind speed (kt) |
| `R35_4qAVG` | Average radius of 35 kt winds (nautical miles) |
| `MSLP` | Minimum sea-level pressure (hPa) |

## 🛰️ Dataset

[**TCIR (Tropical Cyclone Image-to-Intensity Regression)**](Dataset_Link), 2017 subset:

- 4,580 satellite image frames.
- Image dimensions: 201 × 201 pixels.
- Four available channels.
- This project uses only the infrared (IR) channel.

**Dataset split:**
- Training: 70%
- Validation: 15%
- Testing: 15%

<table>
<tr>
<td align="center" width="50%">
<img src="Images/Screenshot 2026-12-31 104216.png" width="100%" alt="Infrared satellite image sample">
<br><sub><b>Infrared Sample</b></sub>
</td>
<td align="center" width="50%">
<img src="Images/Screenshot 2026-12-31 104646.png" width="100%" alt="Another tropical cyclone sample">
<br><sub><b>Another Storm Sample</b></sub>
</td>
</tr>
</table>

## 🧠 Model

**Architecture:** MobileNetV3-Large (pretrained on ImageNet, with the first convolutional layer modified to accept a single-channel input).

The feature extractor is followed by a regression head:

`524 → 256 → 5 outputs`

The regression head incorporates batch normalisation, ReLU activation and dropout.

**Total parameters:** Approximately 3.6 million.

### Training Strategy

| Configuration | Phase 1 | Phase 2 |
|---|---|---|
| Backbone | Frozen | Unfrozen (fine-tuning) |
| Learning Rate | `2e-4` | `2e-5` |
| Optimiser | AdamW | AdamW |
| Loss Function | MSE | MSE |

Both phases use `ReduceLROnPlateau` for learning-rate scheduling and early stopping.

## 📊 Results

### Training Curves

The plotted loss represents the average per-batch root mean squared error across all five outputs in their original units.

<table>
<tr>
<td align="center" width="50%">
<img src="assets/phase1_loss.png" width="100%" alt="Phase 1 training loss">
<br><sub><b>Phase 1: Frozen Backbone</b></sub>
</td>
<td align="center" width="50%">
<img src="assets/phase2_loss.png" width="100%" alt="Phase 2 training loss">
<br><sub><b>Phase 2: Fine-Tuning</b></sub>
</td>
</tr>
</table>

### Predictions

<table>
<tr>
<td align="center" width="50%">
<img src="assets/result_pred.svg" width="100%" alt="Predicted versus actual values">
<br><sub><b>Predicted vs Actual</b></sub>
</td>
<td align="center" width="50%">
<img src="assets/result_extra.svg" width="100%" alt="Additional prediction results">
<br><sub><b>Additional Results</b></sub>
</td>
</tr>
</table>

### Grad-CAM Visualisation

Grad-CAM is used to visualise the image regions influencing the model's wind speed (`Vmax`) predictions.

<p align="center">
<img src="assets/gradcam.png" width="85%" alt="Infrared satellite image with Grad-CAM visualisation">
</p>
<table>
<tr>
<td align="center" width="50%">
<img src="assets/result_pred.svg" width="100%" alt="Predicted versus actual values">
<br><sub><b>Predicted vs Actual</b></sub>
</td>
<td align="center" width="50%">
<img src="assets/result_extra.svg" width="100%" alt="Additional prediction results">
<br><sub><b>Additional Results</b></sub>
</td>
</tr>
</table>

## 🚀 How to Run

1. Download `TCIR-ALL_2017.h5.tar.gz` from the dataset page.
2. Upload the downloaded archive to the root directory of your Google Drive.
3. Open `cyclone.ipynb` in Google Colab.
4. Select a GPU runtime.
5. Execute the notebook cells sequentially.

### Main Libraries

- `torch`
- `torchvision`
- `numpy`
- `pandas`
- `h5py`
- `tables`
- `scikit-learn`
- `matplotlib`
- `seaborn`
- `torchsummary`
- `transformers`
- `grad-cam`
- `torchcam`

## ⚠️ Limitations and Next Steps

The current implementation has several limitations that need to be addressed:

1. **High Validation Error:** Validation error remains high (approximately 287 on the reported loss scale), and sample predictions still deviate considerably from the ground-truth values.

2. **Target Normalisation:** The target variables are not normalised, allowing large-magnitude values such as `MSLP` to dominate the loss function.

3. **Data Leakage:** Images are split randomly, meaning frames from the same tropical cyclone may appear in both training and testing sets. Splitting by storm ID would provide a more reliable evaluation.

4. **Frozen Initial Layer:** During Phase 1, the newly introduced, randomly initialised first convolutional layer is also frozen. This may limit the model's ability to adapt to single-channel infrared imagery.

5. **Spatial Position Estimation:** Predicting longitude and latitude (`lon`, `lat`) directly from a storm-centred image crop is challenging because the crop may not contain sufficient geographic context.

6. **Evaluation Metrics:** Future evaluation should report MAE, RMSE and R² separately for each predicted variable to provide a more meaningful assessment of model performance.

---

**Future Work:** Improve target normalisation, introduce storm-wise data splitting, fine-tune the initial convolutional layer, and explore more robust regression architectures to improve prediction accuracy.
