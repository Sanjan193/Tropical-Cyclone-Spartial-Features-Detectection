# Tropical-Cyclone-Spartial-Features-Detectection

<div align="center">
<h1>🌀 Cyclone Parameter Estimation</h1>
<p><b>Deep learning on satellite imagery with PyTorch and MobileNetV3</b></p>
<p>
<img src="https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white" alt="Python">
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
<img src="https://img.shields.io/badge/Google%20Colab-F9AB00?logo=googlecolab&logoColor=white" alt="Colab">
<img src="https://img.shields.io/badge/status-experimental-yellow" alt="Status">
</p>
<p>
<a href="#-dataset">Dataset</a> •
<a href="#-model">Model</a> •
<a href="#-results">Results</a> •
<a href="#-how-to-run">How to run</a> •
<a href="#%EF%B8%8F-limitations-and-next-steps">Limitations</a>
</p>
</div>
---
Estimating tropical cyclone properties from a single infrared satellite image, using transfer learning with MobileNetV3-Large in PyTorch.
> **Status:** experimental. The pipeline runs end to end, but the model is not yet accurate (see [Limitations](#-limitations-and-next-steps)).
🎯 What it predicts
Output	Meaning
`lon`, `lat`	Storm centre position
`Vmax`	Maximum sustained wind speed (kt)
`R35_4qAVG`	Average radius of 35 kt winds (nautical miles)
`MSLP`	Minimum sea-level pressure (hPa)
🛰️ Dataset
TCIR (Tropical Cyclone for Image-to-intensity Regression), 2017 subset: 4,580 frames of 201×201 pixels with 4 channels. This project uses the infrared channel only.
Split: 70% training, 15% validation, 15% test.
<table>
<tr>
<td align="center" width="50%"><img src="assets/data_ir.svg" width="100%" alt="Infrared sample"><br><sub><b>Infrared sample</b></sub></td>
<td align="center" width="50%"><img src="assets/data_other.svg" width="100%" alt="Another storm sample"><br><sub><b>Another storm sample</b></sub></td>
</tr>
</table>
🧠 Model
MobileNetV3-Large (ImageNet weights, first layer changed to 1 channel) → 524 → 256 → 5 outputs, with batch normalisation, ReLU and dropout. About 3.6M parameters.
	Phase 1	Phase 2
Backbone	Frozen	Unfrozen (fine-tuning)
Learning rate	2e-4	2e-5
Both phases use AdamW, MSE loss, `ReduceLROnPlateau` and early stopping.
📊 Results
Training curves
The plotted loss is the average per-batch root of the MSE, across all five outputs in their original units.
<table>
<tr>
<td align="center" width="50%"><img src="assets/phase1_loss.png" width="100%" alt="Phase 1: frozen backbone"><br><sub><b>Phase 1: frozen backbone</b></sub></td>
<td align="center" width="50%"><img src="assets/phase2_loss.png" width="100%" alt="Phase 2: fine-tuning"><br><sub><b>Phase 2: fine-tuning</b></sub></td>
</tr>
</table>
Predictions
<table>
<tr>
<td align="center" width="50%"><img src="assets/result_pred.svg" width="100%" alt="Predicted vs actual"><br><sub><b>Predicted vs actual</b></sub></td>
<td align="center" width="50%"><img src="assets/result_extra.svg" width="100%" alt="Extra result"><br><sub><b>Extra result</b></sub></td>
</tr>
</table>
Grad-CAM
Regions that influence the wind speed (`Vmax`) output.
<p align="center"><img src="assets/gradcam.png" width="85%" alt="Infrared image and Grad-CAM"></p>
🚀 How to run
Download `TCIR-ALL_2017.h5.tar.gz` from the dataset page and put it in the top level of your Google Drive.
Open `cyclone.ipynb` in Google Colab and select a GPU runtime.
Run the cells in order.
Main libraries: `torch`, `torchvision`, `numpy`, `pandas`, `h5py`, `tables`, `scikit-learn`, `matplotlib`, `seaborn`, `torchsummary`, `transformers`, `grad-cam`, `torchcam`.
⚠️ Limitations and next steps
Validation error remains high (about 287 on the loss above), and sample predictions are far from the true values.
Targets are not normalised, so large values such as `MSLP` dominate the loss.
Frames are split randomly, so images of the same storm can appear in both training and test sets. Splitting by storm ID would be fairer.
Phase 1 also freezes the new, randomly initialised first layer.
Position (`lon`, `lat`) is hard to infer from a storm-centred crop.
Evaluation should report MAE, RMSE and R² for each output separately.
