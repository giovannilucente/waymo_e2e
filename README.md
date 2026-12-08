# E2E Autonomous Driving on the Waymo Dataset

This repository provides a training pipeline for end-to-end trajectory planning
with Waymo driving data. Given images from the vehicle's cameras and a driving
intent (`GO_STRAIGHT`, `GO_LEFT`, or `GO_RIGHT`), a model predicts the vehicle's
future trajectory. The pipeline is designed to work with different model
approaches rather than requiring a variational model.

Two example models are included:

- **CVAE**: a conditional variational autoencoder trained with trajectory
  reconstruction, KL-divergence, and generated-trajectory losses.
- **Trajectory regressor**: a standard supervised model that directly predicts
  the future trajectory and is trained with mean squared error.

Both use the same dataset loader, training/validation loop, ADE metric,
checkpointing, and prediction plots. Select the model by changing `model_type`
near the bottom of `train.py` to `"cvae"` or `"regressor"`. Model-specific
training behavior is isolated behind adapters, so another model can be added
without changing the epoch loop.

The default settings are 20 future trajectory points, 256 x 256 camera images,
a batch size of 4, and 10 epochs. Dataset path and training settings are
configurable in `train.py`.

## Dataset

By default, `train.py` looks for the dataset at `dataset_root/` in the repository.
It expects split directories matching `training_*` and `val_*`, each containing
scene directories with this structure:

The example below shows the eight camera images along with the past and future
trajectories for one dataset sample:

![Example Waymo dataset sample showing camera images, past trajectory, and future trajectory](test/dataset_sample_1546.png)

```text
dataset_root/
├── training_000/
│   └── scene_000/
│       ├── cameras/
│       │   ├── FRONT.jpg
│       │   ├── FRONT_LEFT.jpg
│       │   ├── FRONT_RIGHT.jpg
│       │   ├── SIDE_LEFT.jpg
│       │   ├── SIDE_RIGHT.jpg
│       │   ├── REAR_LEFT.jpg
│       │   ├── REAR.jpg
│       │   └── REAR_RIGHT.jpg
│       ├── past_trajectory.npy
│       ├── future_trajectory.npy
│       └── metadata.json
└── val_000/
    └── ...
```

Each scene needs all eight camera images, both trajectory files, and a
`metadata.json` containing an `intent` field, for example:

```json
{"intent": "GO_STRAIGHT"}
```

The intent must be `GO_STRAIGHT`, `GO_LEFT`, or `GO_RIGHT`. Keep the dataset in
`dataset_root/` under the repository, or mount it there when starting the
container. If you use another location, update `root_dir` in `train.py`.

## Clone and build the Docker image

You need Git and Docker installed. For GPU training, install the NVIDIA Container
Toolkit on the host as well.

```bash
git clone https://github.com/giovannilucente/waymo_e2e.git
cd waymo_e2e
docker build -t waymo_end2end .
```

## Start and enter the container

Run this from the repository directory. Replace `/absolute/path/to/dataset_root`
with the path to your dataset on the host. The repository is mounted at
`/workspace`, so training results are available on the host under `results/`.

```bash
docker run -it \
  --name waymo_end2end_container \
  --gpus all \
  --shm-size=30g \
  -v "$PWD:/workspace" \
  -v "/absolute/path/to/dataset_root:/workspace/dataset_root:ro" \
  -w /workspace \
  waymo_end2end bash
```

The `--gpus all` option requires NVIDIA Container Toolkit; omit it to run without
a GPU. Adjust `--shm-size` if needed for your host. If your dataset is already
in the repository's `dataset_root/` directory, omit the second `-v` option.

The first time you enter the container, install the plotting and progress-bar
packages used by the training script, then start training:

```bash
python3 -m pip install matplotlib tqdm
python3 train.py
```

The CVAE uses pretrained ResNet-50 weights, which may be downloaded the first
time it is initialized. The best checkpoint, validation metrics, and prediction
plots are written under `results/`, in a directory named for the selected model
and loss (for example, `results/cvae_reconstruction_kld/` or
`results/regressor_mse/`).

To re-enter the same container after it has stopped:

```bash
docker start -ai waymo_end2end_container
```

If it is already running, open another shell with:

```bash
docker exec -it waymo_end2end_container bash
```
