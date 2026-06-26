# Trading in Risk Dimensions (TRD)

This repository contains an implementation of the methods described in the research paper **"Trading in Risk Dimensions (TRD)"** by Lester Ingber. The paper proposes a three-shell recursive optimization framework for trading systems that efficiently processes historical and real-time market data to optimize trading strategies while managing portfolio-level risk.

---

## Core Concept

The proposed *Trading in Risk Dimensions (TRD)* system consists of three interconnected shells:

1. **Inner Shell (CMI)**:
   - Canonical Momenta Indicators (CMI) are adaptively fit to incoming market data.
   - This shell analyzes historical and real-time data to compute market indicators using a simple fitting algorithm.

2. **Middle Shell (Risk Management)**:
   - Focuses on portfolio-level risk management.
   - Generates copula-transformed multivariate distributions of different constituent markets.
   - Monte Carlo sampling is used to simulate portfolio distributions and assess risk.

3. **Outer Shell (Trading-Rule Optimization)**:
   - Optimizes trading rules using the *Adaptive Simulated Annealing (ASA)* algorithm.
   - ASA is employed to perform global optimization of the trading system parameters based on historical data.
   - Importance-sampling techniques are applied to weight market distributions and refine trading strategies.

The TRD framework transforms individual market probability distributions into a unified space, facilitating correlation analysis and portfolio-level risk/uncertainty assessments. This approach enables high-resolution real-time trading platform interaction, typically at minute-level granularity.

---

## Repository Structure

This repository provides Python/PyTorch code to implement the TRD methodology. Below is an overview of the key components:

### 1. **Inner Shell: Canonical Momenta Indicators (CMI)**
The `inner_shell` module processes raw market data and computes canonical momenta indicators. This serves as the foundation for subsequent risk management and optimization.

- **Input**: Historical and real-time market data.
- **Output**: Indicator values that represent market trends and momentum.

### 2. **Middle Shell: Risk Management**
The `middle_shell` module handles portfolio-level risk management using statistical methods, such as copula transformations and Monte Carlo sampling.

- **Input**: Multivariate data across various constituent markets.
- **Output**: Simulated portfolio distributions and risk metrics.

### 3. **Outer Shell: Trading Optimization**
The `outer_shell` module applies the Adaptive Simulated Annealing (ASA) algorithm to optimize trading rules based on historical data and the outputs from the inner and middle shells.

- **Input**: Historical trading data, portfolio risk metrics, and market indicators.
- **Output**: Optimized trading rules and system parameters.

---

## Features

- **Recursive Optimization Framework**: Integrates data processing, risk management, and trading optimization into a three-shell structure.
- **Adaptive Simulated Annealing (ASA)**: Uses ASA for global optimization of trading parameters.
- **Real-Time Interaction**: Interfaces with real-time trading platforms at minute resolutions (or customizable scales).
- **Monte Carlo Sampling**: Simulates portfolio distributions for robust risk analysis.
- **Copula Transformations**: Handles multivariate distributions with different marginal probabilities to unify data space for correlation analysis.

---

## Getting Started

### Prerequisites
- Python 3.8 or higher
- PyTorch (for computational tasks)
- Numpy, Pandas (for data manipulation)
- Matplotlib (optional, for visualization)

### Installation
Clone the repository and install the required dependencies:
```bash
git clone https://github.com/username/Trading-in-Risk-Dimensions.git
cd Trading-in-Risk-Dimensions
pip install -r requirements.txt
```

---

## Usage

### Training the Trading System
The `train_trading_system.py` script trains the TRD framework on historical market data:
```bash
python train_trading_system.py --data_path ./data/historical_data.csv --output_path ./models/
```

### Testing and Real-Time Trading
The `test_trading_system.py` script tests the trained system and interfaces with a real-time trading platform:
```bash
python test_trading_system.py --model_path ./models/trained_model.pth --live_data_feed ./data/live_data_feed.csv
```

### Configuration
The system parameters and optimization settings can be adjusted in the `config.yaml` file. Key parameters include:
- Sampling resolution (`minute`, `hour`, etc.)
- ASA optimization settings
- Risk thresholds

---

## Results

The code outputs:
1. **Indicator Metrics**: Computed Canonical Momenta Indicators (CMI) for each market.
2. **Portfolio Risk Analysis**: Simulated risk metrics based on copula-transformed distributions.
3. **Optimized Trading Rules**: Parameters and strategies optimized for the given historical data.

Visualization scripts are provided in the `analysis/` folder for plotting the results and analyzing system performance.

---

## References

- Lester Ingber, *"Trading in Risk Dimensions (TRD)"*, [arXiv link](https://arxiv.org/pdf/0712.2789v2)
- Adaptive Simulated Annealing (ASA): [Official Documentation](https://www.ingber.com/#ASA)

---

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.

---

## Contact

For questions or feedback, please contact the repository maintainer at [email@example.com].