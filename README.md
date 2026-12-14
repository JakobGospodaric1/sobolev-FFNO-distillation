# Distillation of FFNO models using the Sobolev approach

This repository contains the code and the trained models used in the thesis **Sobolev Distillation of Artificial Neural Networks in the CFD Domain** by Jakob Gospodarič.


## User Guide

Here we will provide the instruction for installation of the requirements, how to use the software and how to reproduce results.

### Installation and Setup

Here we will provide instruction for the setup of the Python environment and the installation of the FourierFlow source code and dataset.

#### Project installation from github

To clone the repository, the following commands can be used:

```bash
git clone https://github.com/JakobGospodaric1/sobolev-FFNO-distillation
cd sobolev-FFNO-distillation
```

For the rest of the User Guide the commands are run inside the repository's root folder.

#### Python Environment Setup

To use the provided code, the Python version 3.11 is recommended. This is the version that was used through the development of the project and on the CLAIX cluster. Foundax requires a Python version at least 3.10 or above. All the instructions are given for a Linux environment. To create the Python virtual environment, the following commands can be used:

```bash
apt install python3.11
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

To install the required packages, the following command can be used:

```bash
python -m pip install "jax[cuda12]==0.6.2"
python -m pip install equinox optax scipy matplotlib
python -m pip install "git+https://github.com/FhG-IISB/foundax.git"
```

This setup assumes that the computer has a CUDA 12 compatible GPU. If this is not the case, or the user is on a Windows machine, JAX can be used with CPU only. In this case the line:

```bash
python -m pip install "jax[cuda12]==0.6.2"
```

should be replaced with:

```bash
python -m pip nstall "jax==0.6.2"
```

If the user wishes to generate the JAX teacher model from the original FourierFlow model, or they want to run the Navier-Stokes simulator, they also need to install tourch and PyYAML:

```bash
python -m pip install torch
python -m pip install PyYAML
```

Running the Navier-Stokes simulator additionally requires also this:

```bash
python -m pip install tqdm
```

#### FourierFlow Source Code and Dataset Installation

Here we will provide instructions for obtaining the FourierFlow source code and dataset. This step is needed if the user wants to distill new student models, evaluate them on the test dataset, run the Navier-stokes simulator or manually reproduce the teacher model in JAX. If the user only wants to use pretrained student models, train them, or evaluate them using some other metric (like generating new data), this step can be skipped.

To download the Navier-Stokes dataset, which contains the training and test trajectories, the following commands are used:

```bash
mkdir data
cd data
python -m pip install gdown
python -m gdown "https://drive.google.com/uc?id=1lVgpWMjv9Z6LEv3eZQ_Qgj54lYeqnGl5"
unzip NavierStokes_V1e-5_N1200_T20.zip
rm NavierStokes_V1e-5_N1200_T20.zip
```

Here we also provide the command to download the original weights of the PyTorch implementation of the teacher model. This step is only necessary if the user wants to run the original PyTourch implementation of the teacher model or to convert it to the JAX implementation. The following commands are used:

```bash
wget --continue \
  -O experiments-2021-12-24.tar.gz \
  https://object-store.rc.nectar.org.au/v1/AUTH_c0e4d64401cf433fb0260d211c3f23f8/fourierflow/experiments-2021-12-24.tar.gz
tar -xzf experiments-2021-12-24.tar.gz
rm -f experiments-2021-12-24.tar.gz
```

Here we also provide the command to clone the FourierFlow source code from GitHub. This step is only necessary if the user wants to run the Navier-stokes simulator or the original PyTourch implementation of the teacher model. The commands are:

```bash
git clone https://github.com/alasdairtran/fourierflow.git fourierflow_v020
cd fourierflow_v020
git checkout v0.2.0
```

### Using Pretrained Student Models

The pretrained student models are provided in the folder models. The baseline models are located in the folder `models/students_baseline`, the time matched Sobolev models are located in the folder `models/students_sobolev_matched_time`, and the full 100k step Sobolev models are located in the folder models/students\_sobolev\_100k. We also provide the adaptive versions of the Sobolev models in the folders `models/students_sobolev_adaptive_matched_time` and `models/students_sobolev_adaptive_100k`. The models are named based on their number of hidden channels, Fourier modes, and Fourier layers. For example, the model `student_hidden64_modes16_layers12` is a student model with 64 hidden channels, 16 Fourier modes, and 12 Fourier layers. To load a pretrained student model, the following code can be used:

```python
from pathlib import Path
from helpers.model_loader import load_student_from_save

MODEL_DIR = Path(
    "models/students_sobolev_matched_time/student_hidden64_modes16_layers12"
)

student, config = load_student_from_save(MODEL_DIR)
```

To run the model on a generated trajectory, the following code can be used:

```python
import jax
from helpers.position_features import make_position_features
from helpers.simple_gaussian_rf_2d import sample_gaussian_rf_2d
from helpers.generate_trajectory import generate_student_trajectory

#generate the spatiacl coordinates channels
position_features = make_position_features(64, 64)

#generate random initial vorticity field
initial_field = sample_gaussian_rf_2d(
    jax.random.key(0),
    size=64,
    alpha=2.5,
    tau=7.0,
)

#generate trajectory of 20 steps
trajectory = generate_student_trajectory(
    student,
    initial_field,
    trajectory_length=20,
    pos_student=position_features,
)
```

### Using the JAX Teacher Model

The JAX implementation of the teacher model is provided in `models/teacher`. To load the JAX teacher model, the following code can be used:

```python
from pathlib import Path
from helpers.model_loader import load_teacher_components

TEACHER_DIR = Path(
    "models/teacher"
)

teacher, make_position_features, config = (
    load_teacher_components(TEACHER_DIR)
)
```

To run the model on a generated trajectory, the following code can be used:

```python
import jax
from helpers.simple_gaussian_rf_2d import sample_gaussian_rf_2d
from helpers.generate_trajectory import generate_teacher_trajectory

#generate the spatiacl coordinates channels
position_features = make_position_features(64, 64)

#generate random initial vorticity field
initial_field = sample_gaussian_rf_2d(
    jax.random.key(0),
    size=64,
    alpha=2.5,
    tau=7.0,
)

#generate trajectory of 20 steps
trajectory = generate_teacher_trajectory(
    teacher,
    initial_field,
    trajectory_length=20,
    pos_teacher=position_features,
)
```

### Distilling New Student Models

To distill new student models, we provide two scripts. One is used to train the baseline models, the other to train the Sobolev models. To train a new baseline student model, the following command can be used:

```bash
python train_student_baseline.py \
    --student-hidden-channels 64 \
    --student-n-modes 16 \
    --student-n-layers 24 \
    --save-dir models/students_baseline
```

The arguments are optional, above are provided the default values. The first three arguments specify the number of hidden channels, the number of Fourier modes, and the number of Fourier layers in the student model. The last argument is the directory where the model will be saved. The directory specified is relative to the script location. For the Sobolev student model, the following command can be used:

```bash
python train_student_sobolev.py \
    --total-steps 100000 \
    --sobolev-weight 3 \
    --student-hidden-channels 64 \
    --student-n-modes 16 \
    --student-n-layers 24 \
    --save-dir models/students_sobolev
```

Again, the arguments are optional, and the default values are shown above. The first argument specifies the total number of training steps. The second argument specifies the weight of the Sobolev loss term. Other arguments are the same as in the baseline script.

We also provide the adaptive version of the Sobolev student model training script
(`train_student_sobolev_adaptive.py`), the arguments are the same as for the above Sobolev script.

### Evaluating Models

To evaluate the models we provide the script `evaluate_models.py`:

```bash
python evaluate_models.py \
    --model-type student \
    --model-dir models/students_sobolev_matched_time/student_hidden64_modes16_layers12 \
    --results-dir results/students_sobolev_matched_time \
    --data-path data/NavierStokes_V1e-5_N1200_T20.mat
```

The first three arguments are required. The last one is optional, and displays the default value. The first argument specifies whether the model being evaluated is a student or the teacher model. The second argument specifies the directory where the model is located. The third argument specifies the directory where the results will be saved. This creates a folder at that location with the same name as the model. The last argument specifies the location of the train and test simulation dataset.

To evaluate the Navier-stokes simulator, we provide the script evaluate\_simulator.py:

```bash
python evaluate_simulator.py \
    --resolution 64 \
    --delta-t 0.01 \
    --solver-path fourierflow_v020/fourierflow/builders/synthetic/ns_2d.py \
    --results-dir results/simulators \
    --data-path data/NavierStokes_V1e-5_N1200_T20.mat \
```

All arguments are optional, and the default values are shown above. The first argument specifies the resolution of the simulation grid. The second argument specifies the time step size. The third argument specifies the path to the Navier-Stokes solver script. The fourth argument specifies the directory where the results will be saved. The last argument specifies the location of the train and test simulation dataset. If the resolution is set above 64, the script will first upsample the initial vorticity fields to that resolution, and downsample the results back to 64 for evaluation. If the resolution is set below 64, the script will do the reverse, downsampling the initial vorticity fields to that resolution, and upsampling the results back to 64 for evaluation.

### Reproducing the Teacher Model in JAX

To reproduce the JAX teacher model from the FourierFlow tourch model we provide the script convert\_teacher\_to\_jax.py. The scripts paths are hardcoded, so the folder with the FourierFlow repository (fourierflow\_v020) and the folder with the teacher model weights (experiments) must be the same folder as the script. The script produces the JAX teacher model in the folder models/teacher. To run the script, the following command can be used:

```bash
python convert_teacher_to_jax.py
```
