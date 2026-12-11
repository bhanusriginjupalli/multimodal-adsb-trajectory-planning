# Multimodal Spatio-Temporal Graph Learning for Predictive 4D Aircraft Trajectory Planning

## Overview

This project explores aircraft trajectory prediction using Automatic Dependent Surveillance–Broadcast (ADS-B) data and multimodal deep learning.

It combines temporal learning, spatial graph relationships, and frequency-domain feature extraction to predict an aircraft's future trajectory based on its historical movement.

The framework uses:
- **GRU:** Captures temporal movement patterns.
- **Graph Attention Network (GAT):** Represents spatial relationships between nearby aircraft.
- **DFT–FreMLP–IDFT:** Learns frequency-domain patterns and reconstructs enhanced temporal sequences.
- **Residual Fusion:** Combines spatial and frequency representations with a pretrained GRU prediction backbone.

## Architecture

The framework consists of three complementary components:

1. **Temporal branch:** A pretrained GRU processes historical ADS-B observations.
2. **Spatial branch:** GAT extracts aircraft interaction representations from dynamic traffic graphs.
3. **Frequency branch:** DFT transforms historical observations into the frequency domain, FreMLP learns frequency transformations, and IDFT reconstructs the enhanced sequence.

The spatial and frequency representations are fused to generate a residual correction to the pretrained GRU prediction.

## Dataset and Preprocessing

The dataset contains ADS-B aircraft observations with the following seven input features:

- Latitude
- Longitude
- Altitude
- Velocity
- Heading sine
- Heading cosine
- Vertical rate

**Sequence configuration:**
- Historical input: 60 time steps (10 minutes)
- Prediction horizon: 12 time steps (2 minutes)
- Input shape: `(60, 7)`
- Target shape: `(12, 3)`

The processed dataset contains 491,419 trajectory windows.

| Split | Percentage | Samples |
|---|---:|---:|
| Training | 70% | 342,590 |
| Validation | 15% | 74,767 |
| Testing | 15% | 74,062 |

Splitting is performed by trajectory ID to reduce overlap between windows from the same trajectory.

**Note:** The original ADS-B dataset and generated intermediate arrays are not included in this repository.

## Experimental Results

Held-out test-set results from the implemented experiments:

| Model | ADE (km) | FDE (km) |
|---|---:|---:|
| GRU | 57.5026 | 56.6440 |
| GRU + Frequency | 54.1159 | 53.7219 |
| GRU + GAT + FFT | 52.1329 | 52.1390 |
| GRU + GAT + DFT–FreMLP–IDFT | **27.5536** | **28.6301** |

The DFT–FreMLP–IDFT fusion model achieved approximately 52.08% lower ADE and 49.46% lower FDE than the standalone GRU baseline in these experiments.

ADE and FDE represent horizontal trajectory errors calculated using the Haversine distance.

## Repository Structure

```text
multimodal-adsb-trajectory-planning/
├── data/
│   ├── raw/
│   ├── processed/
│   └── sample/
├── frontend/
│   ├── dashboard2.py
│   ├── phase1_dashboard.py
│   ├── phase2_dashboard.py
│   └── requirements_dashboard.txt
├── models/
│   ├── checkpoints/
│   └── scalers/
├── notebooks/
├── outputs/
├── .gitignore
├── README.md
└── requirements.txt
```

Large datasets, generated outputs, and local environments are excluded from version control.

## Installation

Clone the repository:

```bash
git clone <YOUR-GITHUB-REPOSITORY-URL>
cd multimodal-adsb-trajectory-planning
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

For CUDA-enabled PyTorch installations, install a compatible PyTorch and PyTorch Geometric build for your system.

## Dashboard

Install dashboard dependencies:

```bash
pip install -r frontend/requirements_dashboard.txt
```

Launch the dashboard:

```bash
streamlit run frontend/phase2_dashboard.py
```

The dashboard supports historical ADS-B traffic replay, trajectory prediction visualization, and model performance comparison.

**Data requirement:** The dashboard expects the corresponding processed ADS-B data and demo prediction files. These files are not committed to this repository and must be generated using the project notebooks or supplied separately.

## Technologies

- Python
- PyTorch
- PyTorch Geometric
- NumPy and Pandas
- Scikit-learn
- SciPy
- Streamlit
- Plotly
- Jupyter Notebook

## Future Scope

- Uncertainty-aware trajectory prediction.
- Aircraft conflict detection.
- Risk assessment using predicted trajectories.
- Safer trajectory planning and optimization.
- Integration with live ADS-B data sources.

## Disclaimer

This is an academic research project developed for aircraft trajectory prediction. It is not a certified aviation safety or air traffic control system.