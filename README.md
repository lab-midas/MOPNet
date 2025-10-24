# Multi-frame Image Registration for Automated Ventricular Function Assessment in Single Breath-hold Cine MRI Using Limited Labels

<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.9-ff69b4.svg" /></a>
<a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-1.11-ee4c2c.svg" /></a>
<a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-yellow.svg"></a>
<a href="https://onlinelibrary.wiley.com/doi/10.1002/mrm.70137"><img src="https://img.shields.io/badge/Paper-Accepted-success.svg" /></a>

This work has been accepted for publication in [Magnetic Resonance in Medicine](https://onlinelibrary.wiley.com/doi/10.1002/mrm.70137)
 
## About the Project

This repository contains the official implementation of a deep learning framework for automated ventricular function assessment from fully sampled and accelerated cine MRI.

Unlike existing approaches that treat **registration, reconstruction, and segmentation** independently, our method integrates these tasks in a unified framework to leverage their interdependence:

- **Multi-frame image registration / The MOtion Propagation Network (MOPNet)** encodes temporal dynamics across multiple cardiac frames for consistent motion estimation.  
- **Joint refinement**: motion estimates improve reconstruction and segmentation quality, while segmentation masks provide anatomical guidance for registration.  
- **Automated functional analysis**: volumetric measures and strain are computed directly from accelerated cine MRI, enabling single breath-hold assessments.

### Key Results
- **Robust to undersampling**: reliable ventricular delineation even at high accelerations (up to R=24).  
- **Improved segmentation**: Dice similarity improved by **9–22%** over existing deep learning methods for endocardium, epicardium, and right ventricle.  
- **Clinical accuracy**: Left and right ventricular ejection fraction strongly correlated with manual reference (**r > 0.9**).  
- **Consistent strain analysis** across accelerations, enabling comprehensive ventricular function assessment.  

---

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/lab-midas/MOPNet.git
   cd MOPNet

2. Install the required dependencies:

    ```bash
    pip install -r requirements.txt
   
## Usage 

###  Configure the JSON

Before running the training pipeline, set up your JSON configuration file (e.g., `configs/train_joint_fully_sampled_data.json`). The configuration includes the following sections:

- **data_loader** & **test_data_loader**: Specify dataset paths, batch sizes, and other loader parameters.  
- **model**: Define the model architecture and parameters.  
- **training**: Control which stages to train:  
  - `reg_train` – registration training  
  - `seg_train` – segmentation training  
  - `joint_train` – joint refinement of registration and segmentation  
- **logs**: Paths to save or load checkpoints for each stage.  
- **loss_functions**: Define weights for different loss components.  
- **debug**: Set to `true` to enable debug mode (uses fewer samples and allows GPU selection).  
- **wandbkey**: Optional API key for logging experiments with [Weights & Biases](https://wandb.ai/).  


### Scripts Overview

The repository contains several scripts for motion estimation, segmentation and reconstruction as well as strain analysis and flow field visualization. Key scripts include:

#### `train_joint.py`

This script trains the **MOPSegNet** model for multi-frame registration and segmentation of cine MRI.

**Features:**
- Loads training and test datasets using configuration from a JSON file.
- Sequentially trains:
  1. **Registration network**
  2. **Segmentation network**
  3. **Joint fine-tuning** of both networks
- Saves model checkpoints at each stage.
- Supports debug mode and Weights & Biases (W&B) logging.

**Inputs:**
- JSON config file specifying dataset paths, model parameters, and training options.

**Outputs:**
- Model checkpoints for registration, segmentation, and joint training.

#### `predict_motion.py`

This script predicts **inter-frame motion fields** from cine MRI using a trained **MOPSegNet** model.

**Features:**
- Loads a list of subjects and cine data (H5 or pre-reconstructed `.npy` files) from CSV and directories.
- Supports multiple acceleration factors (R values).
- Predicts forward and backward motion between all frame pairs using neighboring-frame context.
- Preprocesses images, crops outputs, and optionally visualizes flow fields.
- Saves predicted motion fields per slice for further reconstruction or analysis.

**Inputs:**
- CSV file with subject IDs
- H5 dataset or pre-reconstructed images
- Trained model checkpoint (`.pth`)
- JSON configuration file specifying model parameters

**Outputs:**
- Numpy arrays of predicted motion fields per slice and subject.
- Optional visualization of flow fields (requires `flow_vis`).

#### `reconstruct_motion.py`

This script performs **motion-constrained MRI reconstruction** using predicted optical flow fields.

**Features:**
- Loads subject cine MRI data (H5 format) and previously predicted motion fields.
- Supports accelerated imaging (various R values) with sampling masks.
- Uses **low-rank + spatiotemporal TV regularization** for reconstruction.
- Performs motion-constrained reconstruction using forward and adjoint motion operators.
- Saves magnitude images per slice and subject.
- Optional visualization of reconstructed slices.
- Tracks errors for slices that fail reconstruction.

**Inputs:**
- CSV file listing subject IDs
- H5 dataset with complex cine images
- Predicted motion fields from MOPNet
- Sampling mask (generated or loaded from file)
- Model parameters (regularization weights, number of iterations)

**Outputs:**
- Reconstructed images per slice and subject saved as `.npy` files
- Error log for failed reconstructions

## Acknowledgements

This project was inspired and developed with the help of the following repositories:

- [DeepStrain](https://github.com/moralesq/DeepStrain) – for strain analysis techniques.  
- [VideoFlow](https://github.com/XiaoyuShi97/VideoFlow) – for the motion estimation method.

We gratefully acknowledge the authors for making their code publicly available, which greatly facilitated this work.




