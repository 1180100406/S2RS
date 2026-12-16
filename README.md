# S2RS
This is a PyTorch implementation for our paper:

**Model-Free Reward Shaping via Spatial Structure for Sparse-Reward Goal-Conditioned Reinforcement Learning** (AAAI 2027).

Our code is based on official implementation of [GCMR](https://github.com/HaoranWang-TJ/GCMR_ACLG_official) (TNNLS 2024).

## Installation
### Environment Setup
```bash
conda env create -f environment.yml
conda activate s2rs
```
Install a version of [PyTorch](https://pytorch.org/get-started/locally/) compatible with your CUDA environment, and follow the instructions below to install MuJoCo 1.50.

### Install MuJoCo 1.50
The following installation commands are provided for Linux.

1. Download the required files:
   - mjpro150 binaries: [Linux](https://www.roboti.us/download/mjpro150_linux.zip) or [macOS](https://www.roboti.us/download/mjpro150_osx.zip).
   - [mujoco-py 1.50.1.0](https://github.com/openai/mujoco-py/archive/refs/tags/1.50.1.0.zip).
   - [MuJoCo license key](https://www.roboti.us/file/mjkey.txt) (`mjkey.txt`).

2. Extract the downloaded archives into `~/.mujoco` and copy the license key to the appropriate directories:

   ```bash
   mkdir -p ~/.mujoco
   unzip mjpro150_linux.zip -d ~/.mujoco
   unzip 1.50.1.0.zip -d ~/.mujoco
   cp mjkey.txt ~/.mujoco/
   cp mjkey.txt ~/.mujoco/mjpro150/bin/
   ```

3. Add environment variables to `~/.bashrc`:

   ```bash
   vim ~/.bashrc
   export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:~/.mujoco/mjpro150/bin
   export MUJOCO_KEY_PATH=~/.mujoco
   source ~/.bashrc
   ```

4. Install `mujoco-py`:

   ```bash
    cd ~/.mujoco/mujoco-py-1.50.1.0
    pip install -r requirements.txt
    pip install -r requirements.dev.txt
    python setup.py install
   ```

## Usage
### Training & Evaluation
#### Maze Navigation Tasks

- **Ant Maze (U-shape)**

  ```bash
  ./scripts/s2rs_ant_maze_u.sh ${reward_shaping} ${timesteps} ${gpu} ${seed}
  ./scripts/s2rs_ant_maze_u.sh sparse 5e5 0 2
  ./scripts/s2rs_ant_maze_u.sh dense 5e5 0 2
  ```

- **Ant Maze (Bottleneck)**

  ```bash
  ./scripts/s2rs_ant_maze_bottleneck.sh ${reward_shaping} ${timesteps} ${gpu} ${seed}
  ./scripts/s2rs_ant_maze_bottleneck.sh sparse 5e5 0 2
  ```

- **Ant Maze (Medium)**

  ```bash
  ./scripts/s2rs_ant_maze_medium.sh ${reward_shaping} ${timesteps} ${gpu} ${seed}
  ./scripts/s2rs_ant_maze_medium.sh sparse 10e5 0 2
  ```

- **Point Maze (Large)**

  ```bash
  ./scripts/s2rs_point_maze.sh ${reward_shaping} ${timesteps} ${gpu} ${seed}
  ./scripts/s2rs_point_maze.sh sparse 10e5 0 2
  ```

#### Robotic Manipulation Tasks

- **Pusher and Reacher**

  ```bash
  ./scripts/s2rs_fetch.sh ${env} ${timesteps} ${gpu} ${seed}
  ./scripts/s2rs_fetch.sh Pusher-v0 5e5 0 2
  ./scripts/s2rs_fetch.sh Reacher3D-v0 3e5 0 2
  ```

- **FetchPush**

  ```bash
  ./scripts/s2rs_openai_fetch.sh ${env} ${timesteps} ${gpu} ${seed}
  ./scripts/s2rs_openai_fetch.sh FetchPush-v1 4e5 0 2
  ```
