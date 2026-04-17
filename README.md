# Double Inverted Pendulum RL Environment

A comprehensive Reinforcement Learning project that trains an agent to balance a double inverted pendulum. The environment is built from scratch using `pymunk` for robust 2D physics simulation and `pygame` for rendering. The agent is trained using the Proximal Policy Optimization (PPO) algorithm provided by `stable-baselines3`.

## Table of Contents
- [Features](#features)
- [Project Structure](#project-structure)
- [Environment Details](#environment-details)
  - [Observation Space](#observation-space)
  - [Action Space](#action-space)
  - [Reward Functions](#reward-functions)
- [Requirements](#requirements)
- [Installation & Setup](#installation--setup)
  - [Using Docker (Recommended)](#using-docker-recommended)
  - [Local Setup](#local-setup)
- [Usage](#usage)
  - [Training the Agent](#training-the-agent)
  - [Evaluating and Visualizing](#evaluating-and-visualizing)

## Features
- **Custom Gymnasium Environment:** Fully compliant with `gymnasium` API and `stable-baselines3`.
- **Physics Simulation:** Realistic rigid-body physics based on `pymunk` encompassing gravity, mass, friction, and joint constraints.
- **PPO Training:** Advanced policy gradient method training loop with tensorboard logging.
- **Reward Shaping:** Comparison between a simple baseline reward and a shaped reward that penalizes undesired behaviors.
- **Dockerized Workflow:** Simple, containerized environment for ensuring reproducible builds and execution.

## Project Structure
```text
.
├── Dockerfile                  # Docker image definition
├── docker-compose.yml          # Container orchestration for training and eval
├── environment.py              # The DoublePendulumEnv Gym environment
├── evaluate.py                 # Script to load a trained model, visualize, and generate GIFs
├── train.py                    # Script to perform PPO training and log metrics
├── requirements.txt            # Python dependencies
├── logs/                       # TensorBoard output logs
├── media/                      # Generated evaluation GIFs and videos
└── models/                     # Saved PPO model checkpoints
```

## Environment Details

### Observation Space
The state of the pendulum is represented by a 6-dimensional continuous vector:
- `cart_x`: The horizontal position of the cart.
- `cart_vx`: The horizontal velocity of the cart.
- `theta1`: The angle of the lower pole (relative to vertical).
- `omega1`: The angular velocity of the lower pole.
- `theta2`: The angle of the upper pole (relative to the lower pole).
- `omega2`: The angular velocity of the upper pole.

### Action Space
A single continuous action in the range `[-1.0, 1.0]` representing the lateral force applied to the cart. 

### Reward Functions
The environment supports two types of reward functions:
- **Baseline**: 
  The goal is to keep the double pendulum upright. Both poles' angles are used to compute `cos(theta1) + cos(theta2)`. This provides a continuous reward peak of 2.0 when fully vertical.
- **Shaped**: 
  To encourage a stable and realistic policy, penalties are applied:
  - `Center Penalty`: Penalizes distance from the center track to avoid drifting to the edges.
  - `Angular Velocity Penalty`: Penalizes high-speed spinning and chaotic wiggling.
  - `Action Penalty`: Penalizes excessively large forces at every timestep.

## Requirements
- Python 3.9+
- `pygame`
- `pymunk`
- `gymnasium`
- `stable-baselines3`
- `torch`
- Docker & Docker Compose (Optional but recommended)

## Installation & Setup

### Using Docker (Recommended)
1. Ensure Docker and Docker Compose are installed on your machine.
2. Build the image:
```bash
docker-compose build
```

_Note for Windows/macOS Users: If evaluating using the Docker container directly, you may need an X-Server (like Xming or XQuartz) configured to forward display graphics from the container._

### Local Setup
If you prefer running locally without Docker:
1. Clone the repository and navigate to the directory:
```bash
cd double-pendulum-ppo
```
2. Create a virtual environment and install dependencies:
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

pip install -r requirements.txt
```

## Usage

### Training the Agent
To start training the PPO agent, run:

**Via Docker:**
```bash
docker-compose run train
```
**Locally:**
```bash
python train.py
```
This will train the models and save checkpoints in the `models/` directory, while logging training metrics to the `logs/` directory.

### Evaluating and Visualizing
To evaluate a trained agent, render the physics environment, and capture the performance:

**Via Docker:**
```bash
docker-compose run evaluate
```
**Locally:**
```bash
python evaluate.py
```
Evaluation scripts typically look for the best-performing models in `models/` and save GIFs/videos demonstrating the agent in the `media/` directory.
