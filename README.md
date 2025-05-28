# Feature Extraction for Shape, Volumetric and Strain related features from Cardiac MRI

<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.9-ff69b4.svg" /></a>
<a href="https://www.tensorflow.org/"> <img src="https://img.shields.io/badge/TensorFlow-2.8-2BAF2B.svg" /></a>
<a href="https://opensource.org/licenses/MIT"><img src="https://img.shields.io/badge/License-MIT-yellow.svg"></a>

## About the Project

This project provides an integrated framework for extracting cardiac features: Shape features (maximum 2D/3D diameters), Volumetric Features (diastolic & systolic volumes, stoke volumes, ejection fraction) and Global Lagrange Strain (radial & circumferential) for Left and Right Ventricles and Myocardium. This pipeline integrate deep learning based MOPNet (Motion Propagation Netwrok for optical flow estimation), DeepStrain (for Strain calculation module) and open-source framework Pyradiomics (for shape & volumetric features).

## Pre-Installation Tips

Please follow MIDAS Wiki (https://github.com/lab-midas/midaswiki) for virtual environment setup and other important configurations before installing the source code.

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/lab-midas/MOPNet.git
   cd MOPNet
   ```

2. Install the required dependencies specific to feature extraction:

    ```bash
    pip install -r requirements_fx.txt
    ```

This model includes MOPNet & DeepStrain in the repo itself. Pyradiomics is a dependency that need to be installed as a part of requirement_fx.txt file.

## Shape-Feature Extraction

### modify the parameters in params.yml as needed

| Variable                 | Description                                            | Example                           |
| ------------------------ | ------------------------------------------------------ | ----------------------------------|
| `ukbb_data_path`         | Path to segmented images for UKBB                      | `"./sa_heart/seg/"`               |
| `nako_data_path`         | Path to segmented images for NAKO                      | `"./sa_heart/seg/"`               |
| `nako_data_path_raw`     | Path to raw images for UKBB                            | `"./sa_heart/raw/"`               |
| `ukbb_data_path_raw`     | Path to raw images for NAKO                            | `"./sa_heart/raw/"`               |
| `aha_plot_path`          | Path to save AHA plots                                 | `"eval/AHA/"`                     |
| `strain_path`            | Path to save strain tensors (Err, Ecc)                 | `"eval/STRAIN/"`                  |
| `model_config_json_path` | Path for MOPNet config.json to run predict flow        | `"./configs/train_reg_acc.json"`  |
| `flo_save_dir`           | Path to save optical flows                             | `"./motion_v06"`                  |
| `ckpt_path`              | Location of your trained MOPNet weights or .pth file   | `"./checkpoint/mopnet.pth"`       |

For Pyradiomics, the customization can be done based on the required features here:
   (https://pyradiomics.readthedocs.io/en/latest/customization.html)

DeepStrain model can be referred here: (https://github.com/moralesq/DeepStrain)

### code structure for fx-framework
   ``` bash
   data/                                                       # data loader and config folder
   ├── params.yml                                                    # config file
   ├── data_loader_feature_extraction.py                             # data loader
   eval/                                                       # features extraction fundamental code folder
   ├── AHA                                                           # default save path for AHA plot and polar maps 
   │   └── nako                                                            # nako data saved
   │   └── ukbb                                                            # ukbb data saved
   ├── STRAIN                                                        # default save path for strain tesnors
   │   └── nako                                                            # nako data saved
   │   └── ukbb                                                            # ukbb data saved
   ├── bullseye_plot.py                                              # bullseye plot module
   ├── eval_ventricular_function.py                                  # volume calculation module
   ├── plots.py                                                      # plotting module 
   ├── strain.py                                                     # strain computation module and auxulliaries
   ├── ShapeFeatures_NAKO.csv                                        # shape features for nako (extracted data)
   ├── ShapeFeatures_UKBB.csv                                        # shape features for nako (extracted data)
   ├── SubjectList_nako.csv                                          # subject list for nako (frames,ES,ED,dimesnions)
   ├── SubjectList_nako.csv                                          # subject list for ukbb (frames,ES,ED,dimesnions)
   motion_v06/                                                  # optical flow fields save folder
   │   └── nako                                                       # nako flow saved
   │   └── ukbb                                                       # ukbb flow saved
   scripts/                                                     # scripts for running MOPNet model
   │   └── predict_flow_new.py                                        # optical flow extraction module
   fearure_extraction.py                                        # feauture extraction main module
```

### Code running

1. Please configure the necessary paths and variables in "./data/params.yml" file.

2. Adapt the flag variables for activating specific segments of feature-extraction framework.

| Flag              | Description                                                |  Remarks
| ----------------- | ---------------------------------------------------------- | -------------------------------------------------------------
| `nako_enabled`  | Enable processing of NAKO dataset                          | By default all subjects will be processed
| `ukbb_enabled`  | Enable processing of UK Biobank dataset                    | By default all subjects will be processed
| `calc_strain`   | Calculate strain and write to .csv                         | StrainFeatures.csv will be appended with each run
| `plot`          | Generate AHA plots and save them                           | The plots are saved in /eval/AHA, check params.yml
| `phase`         | Specify how to compute flow, "all" for all frames (MM x NN x slc x 2 x Tf , ED) | If "ES" then only (ES, ED) flow will be calculated (MM x NN x slc x 2, ED)
| `save_polarmap` | Save polar maps for Err & Ecc i.e V_ecc & V_err            | The plots are saved in /eval/AHA, check params.yml
| `load_flo`      | Load precomputed motion flow data only if available        | Same as save_flo_dir path, saving and reading from same location
| `save_flo`      | Save motion flow data after computation                    | The flows are saved in /motion_v06, check params.yml
| `features`      | List of features to extract (e.g., strain, shape)          | By default ["strain", "shape"]

   #### NOTE:
      1. save_flo and load_flo cannot be used at the same time (not logical)
      2. save_flow can be used when needed to save. But load_flo can only used if the flow fileds are already saved.
      3. nako_enabled and ukbb_enabled, by default load all subjects. To process for a subset of subjects, change in code directly.
      4. "Understand & Change the Code accordingly"


3. Main file for feature extraction (either python run or use sbatch):
   ```bash
   python run feature_extraction.py --nako_enabled --ukbb_enabled --calc_strain --phase all --plot --save_polarmap --save_flo --features strain shape
   ```
