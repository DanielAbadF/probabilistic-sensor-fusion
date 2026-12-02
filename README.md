
# Probabilistic Sensor Fusion for Robot Localization

A comparative study of Bayesian state estimation methods for nonlinear robot localization, combining synthetic experiments, information-theoretic sensor selection, and real-world validation.

Developed as part of the **Multimodal Sensor Fusion and Navigation** course of the Erasmus Mundus Joint Master's programme in Artificial Intelligence for Image Processing and Computer Vision (IPCVAI).

## Overview

This project investigates the strengths and limitations of three probabilistic state estimation algorithms:

- Extended Kalman Filter (EKF)
- Unscented Kalman Filter (UKF)
- Particle Filter (PF)

The objective is to understand how their performance changes under different conditions, including measurement noise, missing observations, initial uncertainty, multimodal distributions, and computational constraints.

All filters are implemented from scratch using NumPy.

## Multimodal Localization

A Gaussian distribution cannot adequately represent every localization problem. In particular, ambiguous observations may produce multiple plausible hypotheses about the robot's state.

The following experiment demonstrates how a Particle Filter preserves two localization hypotheses until an additional landmark becomes available.

<p align="center">
  <img src="results/animations/multimodal_localization.gif" width="100%">
</p>

The Particle Filter maintains a multimodal posterior distribution, while EKF and UKF approximate the uncertainty using a single Gaussian.

At t = 10 s, a second landmark resolves the ambiguity.

| Method | RMSE before disambiguation | RMSE after disambiguation |
|---|---:|---:|
| EKF | 6.1093 m | 0.8231 m |
| UKF | 3.9265 m | 0.5298 m |
| Particle Filter | 5.1517 m | **0.0874 m** |

Results are averaged over 10 Monte Carlo trials.

After disambiguation, the Particle Filter reduces the position RMSE by approximately 89.4% compared with EKF and 83.5% compared with UKF.

The posterior mass near the correct symmetry branch increases from approximately 0.5 to nearly 1.

## Real-World Localization

The implemented filters are evaluated using the UTIAS Multi-Robot Cooperative Localization and Mapping (MR.CLAM) dataset.

<p align="center">
  <img src="results/animations/real_localization_robot1.gif" width="100%">
</p>

The experiment uses Robot 1 from Dataset 1, combining real odometry and range-bearing measurements of 15 known static landmarks.

The first 300 seconds are used for sensor noise calibration. The remaining 1190.4 seconds are used for evaluation, with a known initial pose.

| Method | Position RMSE | Heading RMSE | Runtime |
|---|---:|---:|---:|
| Dead reckoning | 4.3407 m | 82.3496° | — |
| EKF | 0.1486 m | 6.7230° | **0.455 s** |
| UKF | **0.1416 m** | **6.6594°** | 1.093 s |
| Particle Filter | 0.1642 m | 6.8647° | 3.954 s |

The UKF achieves a 96.7% reduction in position RMSE compared with dead reckoning, while the EKF provides a competitive accuracy-runtime trade-off.

<p align="center">
  <img src="results/real_localization/trajectories.png" width="100%">
</p>

Runtime measurements are hardware-dependent.

### Data Association and Noise Calibration

An inconsistency involving two landmark barcode associations was identified by analyzing measurement residuals exclusively within the calibration interval.

Correcting the associations substantially reduced the estimated measurement noise:

| Measurement residual RMS | Original | Corrected |
|---|---:|---:|
| Range | 1.2165 m | 0.1394 m |
| Bearing | 49.927° | 2.274° |

The original dataset files remain unchanged. The correction is applied during data loading and is restricted to the verified dataset and robot configuration.

## Mathematical Framework

### State-Space Model

The robot is represented by a three-dimensional state:

$$
\mathbf{x}_t =
\begin{bmatrix}
x_t & y_t & \theta_t
\end{bmatrix}^{T}
$$

The control input contains linear and angular velocities:

$$
\mathbf{u}_t =
\begin{bmatrix}
v_t & \omega_t
\end{bmatrix}^{T}
$$

The nonlinear stochastic motion model is:

$$
\mathbf{x}_t =
f(\mathbf{x}_{t-1}, \mathbf{u}_t)
+ \mathbf{w}_t
$$

where

$$
\mathbf{w}_t \sim \mathcal{N}(0,Q).
$$

The discrete motion function is defined as:

$$
f(\mathbf{x},\mathbf{u}) =
\begin{bmatrix}
x + v\Delta t\cos\theta \\
y + v\Delta t\sin\theta \\
\theta + \omega\Delta t
\end{bmatrix}
$$

### Observation Model

Each landmark provides a range-bearing observation:

$$
\mathbf{z}_{t,i} =
h(\mathbf{x}_t,\mathbf{l}_i)
+ \boldsymbol{\epsilon}_{t,i}
$$

where

$$
\boldsymbol{\epsilon}_{t,i}
\sim \mathcal{N}(0,R).
$$

For a landmark located at $(l_x,l_y)$:

$$
h(\mathbf{x},\mathbf{l}) =
\begin{bmatrix}
\sqrt{(l_x-x)^2+(l_y-y)^2}\\
\operatorname{atan2}(l_y-y,l_x-x)-\theta
\end{bmatrix}
$$

Angular states and residuals are handled using periodic angle normalization.

### Bayesian Filtering

The filtering problem consists of recursively estimating the posterior distribution:

$$
p(\mathbf{x}_t \mid \mathbf{z}_{1:t},\mathbf{u}_{1:t})
$$

Each filter uses a different representation or approximation of this distribution.

| Method | Representation | Nonlinear transformation |
|---|---|---|
| EKF | Gaussian | First-order linearization |
| UKF | Gaussian | Unscented transform |
| PF | Weighted samples | Monte Carlo propagation |

The Particle Filter uses adaptive resampling based on the effective sample size:

$$
N_{\mathrm{eff}} =
\frac{1}{\sum_{i=1}^{N}w_i^2}.
$$

## Experimental Evaluation

The synthetic experiments investigate several complementary aspects of probabilistic localization.

### 1. Baseline Localization

Under low uncertainty and frequent observations, all three filters achieve similar localization accuracy.

<p align="center">
  <img src="results/baseline/trajectories.png" width="75%">
</p>

### 2. Sensor Dropout

All landmark observations are disabled between t = 10 s and t = 20 s.

The filters continue estimating the robot's state using the motion model alone. Their uncertainty increases until observations become available again.

<p align="center">
  <img src="results/sensor_dropout/uncertainty_evolution.png" width="75%">
</p>

Position uncertainty is quantified through the trace of the position covariance:

$$
\operatorname{tr}(P_{xy}) =
\sigma_x^2+\sigma_y^2.
$$

| Method | Baseline RMSE | Dropout RMSE |
|---|---:|---:|
| EKF | 0.0500 m | 0.1087 m |
| UKF | 0.0500 m | 0.1070 m |
| Particle Filter | 0.0502 m | 0.1020 m |

These results correspond to a single seeded realization.

### 3. Measurement Noise Sensitivity

The measurement noise covariance is scaled according to:

$$
R_k = k^2R.
$$

Five noise levels are evaluated using 10 Monte Carlo trials per configuration.

<p align="center">
  <img src="results/noise_sensitivity/noise_sensitivity.png" width="80%">
</p>

| Noise multiplier | EKF | UKF | Particle Filter |
|---:|---:|---:|---:|
| 0.25x | 0.0226 m | 0.0226 m | 0.0227 m |
| 0.5x | 0.0357 m | 0.0357 m | 0.0358 m |
| 1x | 0.0538 m | 0.0538 m | 0.0541 m |
| 2x | 0.0798 m | 0.0798 m | 0.0803 m |
| 4x | 0.1186 m | 0.1186 m | 0.1194 m |

All three methods exhibit similar degradation as measurement noise increases under correctly specified noise models.

### 4. Initial State Uncertainty

The sensitivity of each filter to inaccurate initialization is evaluated by varying the initial position and orientation uncertainty.

<p align="center">
  <img src="results/initial_uncertainty/initial_uncertainty.png" width="100%">
</p>

With an initial position standard deviation of 2 m and an angular standard deviation of 30°, the Particle Filter exhibits greater early localization error than EKF and UKF when using 2000 particles.

### 5. Particle Count Sensitivity

The number of particles is varied to investigate the trade-off between estimation accuracy and computational cost.

<p align="center">
  <img src="results/particle_count/accuracy_and_runtime.png" width="100%">
</p>

| Particles | Early RMSE | Global RMSE | Median runtime |
|---:|---:|---:|---:|
| 500 | 0.2560 m | 0.0869 m | 0.112 s |
| 1000 | 0.2033 m | 0.0758 m | 0.166 s |
| 2000 | 0.1582 m | 0.0675 m | 0.271 s |
| 5000 | 0.1299 m | 0.0631 m | 0.579 s |
| 10000 | 0.1301 m | 0.0630 m | 1.502 s |

Increasing the number of particles generally improves accuracy, but the improvement diminishes as computational cost increases.

### 6. Information-Based Sensor Selection

When the number of available observations is limited, selecting the most informative measurements becomes a sensor management problem.

The expected information gain is approximated using the locally linearized Gaussian observation model:

$$
I(X;Z) \approx
\frac{1}{2}
\log
\frac{\det(CPC^T+R)}{\det R}.
$$

A greedy selection strategy sequentially selects landmarks according to their expected information gain, updating the predicted covariance after each selection.

Three strategies are compared:

- Random selection
- Nearest-landmark selection
- Mutual-information-based selection

<p align="center">
  <img src="results/sensor_selection/accuracy_and_runtime.png" width="100%">
</p>

| Observation budget | Random | Nearest | Information gain |
|---:|---:|---:|---:|
| 1 | 0.0826 m | 0.0975 m | **0.0795 m** |
| 2 | 0.0690 m | 0.0668 m | **0.0656 m** |
| 3 | 0.0616 m | **0.0588 m** | 0.0593 m |

Using all five landmarks produces an RMSE of 0.0539 m.

Selecting two landmarks using information gain reduces the number of measurements by 60%, with a corresponding increase of approximately 21.7% in position RMSE.

Information-based selection introduces additional computational overhead. Its practical benefit therefore depends on the cost of acquiring and processing observations.

## Project Structure

```text
probabilistic-sensor-fusion/
├── src/
│   ├── filters/
│   │   ├── ekf.py
│   │   ├── ukf.py
│   │   └── particle.py
│   ├── information.py
│   ├── motion.py
│   ├── mrclam.py
│   ├── real_data.py
│   ├── sensors.py
│   ├── simulation.py
│   └── visualization.py
├── experiments/
│   ├── animate_multimodal.py
│   ├── animate_real.py
│   ├── export_results.py
│   ├── initial_uncertainty.py
│   ├── inspect_mrclam.py
│   ├── multimodal_localization.py
│   ├── noise_sensitivity.py
│   ├── particle_count.py
│   ├── real_localization.py
│   └── sensor_selection.py
├── datasets/
├── results/
│   └── animations/
├── main.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/DanielAbadF/probabilistic-sensor-fusion.git
cd probabilistic-sensor-fusion
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the Experiments

All commands should be executed from the root directory of the repository.

### Synthetic experiments

```bash
python main.py
python main.py --dropout

python -m experiments.noise_sensitivity
python -m experiments.initial_uncertainty
python -m experiments.particle_count
python -m experiments.multimodal_localization
python -m experiments.sensor_selection
```

The number of Monte Carlo trials can be configured:

```bash
python -m experiments.noise_sensitivity --trials 30
```

### Dataset Preparation

Download Dataset 1 from the official UTIAS MR.CLAM dataset website:

https://asrl.utias.utoronto.ca/datasets/mrclam/

Alternatively, a publicly accessible copy is available at:

https://github.com/1988kramer/UTIAS-practice

Place the extracted dataset in:

```text
datasets/MRCLAM_Dataset1/
```

The required files for Robot 1 are:

```text
Barcodes.dat
Landmark_Groundtruth.dat
Robot1_Groundtruth.dat
Robot1_Odometry.dat
Robot1_Measurement.dat
```

The original dataset is not included in this repository.

### Real-world experiments

Inspect the dataset:

```bash
python -m experiments.inspect_mrclam
```

Run the localization benchmark:

```bash
python -m experiments.real_localization
```

### Exporting Results

Export all experimental figures and numerical summaries:

```bash
python -m experiments.export_results --svg
```

Export an individual experiment:

```bash
python -m experiments.export_results --experiment real_localization
```

Generate the animations:

```bash
python -m experiments.animate_multimodal
python -m experiments.animate_real
```

All outputs are saved in the `results/` directory.

## Main Findings

- EKF and UKF provide accurate and computationally efficient estimates when the posterior distribution is approximately Gaussian.
- Particle Filter performance depends strongly on the number of particles and the initial uncertainty.
- Increasing the number of particles introduces a clear accuracy-runtime trade-off.
- Particle Filters can preserve multiple localization hypotheses and achieve substantially better accuracy after disambiguation.
- Bayesian filters propagate uncertainty during periods without measurements.
- Information-theoretic sensor selection can reduce the number of observations required for localization.
- Accurate sensor calibration and data association are essential for real-world state estimation.

## Limitations

The experimental conclusions are specific to the investigated scenarios.

Most synthetic experiments use 10 Monte Carlo trials. Reported standard deviations describe variability across trials rather than statistical confidence intervals.

The real-world benchmark considers a single robot and dataset sequence, known landmark positions, and a known initial pose.

The measurement noise models are assumed to be stationary, and real-world observations are synchronized onto a fixed temporal grid.

The information gain criterion relies on a local Gaussian approximation and does not guarantee minimum position RMSE.

## References

1. Thrun, S., Burgard, W., and Fox, D. (2005). *Probabilistic Robotics*. MIT Press.

2. Julier, S. J., and Uhlmann, J. K. (2004). Unscented filtering and nonlinear estimation. *Proceedings of the IEEE*, 92(3), 401–422.

3. Arulampalam, M. S., Maskell, S., Gordon, N., and Clapp, T. (2002). A tutorial on particle filters for online nonlinear/non-Gaussian Bayesian tracking. *IEEE Transactions on Signal Processing*, 50(2), 174–188.

4. Leung, K. Y. K., Halpern, Y., Barfoot, T. D., and Liu, H. H. T. (2011). The UTIAS multi-robot cooperative localization and mapping dataset. *The International Journal of Robotics Research*, 30(8), 969–974.

   https://doi.org/10.1177/0278364911398404

## Author

**Daniel Abad Fundora**

Erasmus Mundus Joint Master's in Artificial Intelligence for Image Processing and Computer Vision (IPCVAI).

Pázmány Péter Catholic University — Multimodal Sensor Fusion and Navigation, 2026.
