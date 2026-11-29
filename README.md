
<div align="center">

# Isoconversional Kinetics Analyzer

**Professional Desktop Application & Python Library for Non-Isothermal Thermal Analysis (TGA/DSC)**

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Release](https://img.shields.io/badge/Release-v2.1.1-success.svg)](CHANGELOG.md)
[![Tests](https://img.shields.io/badge/Tests-511%20Passed-brightgreen.svg)]()
[![Zero SciPy](https://img.shields.io/badge/Dependencies-NumPy%20%2B%20pandas-blueviolet.svg)]()
[![GUI](https://img.shields.io/badge/GUI-customtkinter-1f6feb.svg)](https://github.com/TomSchimansky/CustomTkinter)

</div>

---

## 📌 Overview

**Isoconversional Kinetics Analyzer** is a complete, publication-grade toolkit designed for researchers, chemists, and materials scientists. It extracts the activation energy **Eₐ(α)** — and the full kinetic triplet **A(α), f(α)** — from non-isothermal TGA/DSC experiments.

Built entirely on **NumPy + pandas** with a strict **Zero-SciPy dependency** for the core mathematics, it ships as both a modern desktop GUI and a scriptable Python library.

---

## 🚀 Key Features (v2.1.1)

*   **📥 Smart Import Wizard:** Load raw `.xls`, `.xlsx`, or `.txt` instrument files. Map your X/Y columns manually, auto-detect decomposition peaks, and handle corrupted files via a built-in Manual Data Editor.
*   **👁️ Mathematical Transparency:** Visually see the math! The GUI dynamically shades the peak area (\(A_{total}\)) and plots the conversion curve \(\alpha = A_i / A_{total}\) with a vertical \(T_{0.5}\) marker.
*   **🛡️ Physical Validation:** Built-in safeguards check that \(T_1 < T_2 < T_3 < T_4\) at \(\alpha=0.5\). If the heating rates or baselines are out of order, the app warns you before calculating impossible results.
*   **✂️ Partial Data Support:** Load 1 to 3 files just to preview them. (Note: Kinetics requires exactly 4 files, so the "Run Analysis" button stays safely disabled until all 4 are loaded).
*   **📊 Publication-Ready Plots:** 6 journal presets (ACS, RSC, Nature, Elsevier, Colorblind, Monochrome), confidence bands, and one-click exports to PNG, SVG, PDF, TIFF, Excel, and Origin-compatible TXT.
*   **⏳ Lifetime Prediction:** Arrhenius shelf-life extrapolation with Eₐ ±10% bounds and acceleration factors.

---

## 🖼️ Screenshots

| Startup Splash Screen | Import Wizard (Raw Data) | (Auto-Detect Peak) |
|:---:|:---:|
| ![Splash Screen](screenshots/splash_screen.png) | ![Auto detect peak](screenshots/auto_detect_peak.png) |
| **Model Fitting (Coats-Redfern)** | **Arrhenius Life Time Prediction** |
| ![Model Fitting](screenshots/model_fitting_tab.png) | ![Prediction](screenshots/life_time_prediction.png) |

---

## 🔬 The Six Methods

The software implements six standard isoconversional methods from scratch:

| Method | Type | Core Equation |
| :--- | :--- | :--- |
| **Friedman** | Differential | \(\ln(\beta \cdot d\alpha/dT) = \ln(A \cdot f(\alpha)) - E_a/(RT)\) |
| **FWO** | Integral | \(\ln(\beta) = \text{const} - 1.052 \cdot E_a/(RT)\) |
| **KAS** | Integral | \(\ln(\beta/T^2) = \text{const} - E_a/(RT)\) |
| **Starink** | Integral | \(\ln(\beta/T^{1.92}) = \text{const} - 1.0008 \cdot E_a/(RT)\) |
| **Vyazovkin** | Iterative | Minimizes the non-linear objective \(\Phi(E_a)\) (2001 windowed form) |
| **KTH** | Differential | Original discretised-Arrhenius method from thesis Chapter VII |

### Bonus Methods
*   **Coats-Redfern Model Fitting:** Screens 17 candidate models against a model-free reference \(E_a\) to prevent the *kinetic compensation effect* from giving false positives.
*   **Malek's Method (KTH Full Triplet):** Recovers \(A(\alpha)\) and \(f(\alpha)\) using master-plot identification over 13 standard solid-state models.

---

## 💻 Quick Start

### 1. Installation
```bash
git clone https://github.com/khadev/Isoconversional-Kinetics-Analyzer.git
cd Isoconversional-Kinetics-Analyzer
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

### 2. Launch the GUI
```bash
isokinetics-gui
# OR
python run.py
```

### 3. Use as a Python Library
```python
from isokinetics import data_loader, kinetics, plotter

# Load data (5-column or 4-column raw)
df = data_loader.load_data("sample_data/matric_121459.txt")
df = data_loader.interpolate_alpha(df, step=0.01)

betas = [3.0, 5.0, 7.0, 10.0] # K/min

# Run methods
results = {
    "Friedman": kinetics.friedman(df, betas),
    "KAS": kinetics.kas(df, betas),
    "Vyazovkin": kinetics.vyazovkin(df, betas)
}

print({k: kinetics.average_ea(v) for k, v in results.items()})
```

---

## 📁 Data Formats

The app intelligently detects your data format:

**Processed Data (5 columns):**
```text
alpha   T1      T2      T3      T4
0.01    502.95  518.85  542.95  587.91
0.02    510.97  527.29  550.97  593.09
```

**Raw Data (4 columns):** 
```text
T1      T2      T3      T4
502.95  518.85  542.95  587.91
```
*(The app will prompt you to generate the \(\alpha\) grid and interpolate the temperatures).*

---

## 🧪 Validation & Testing

This software is heavily tested to ensure it meets academic rigor standards. The suite includes a **synthetic ground-truth test** (a first-order Arrhenius reaction with \(E_a = 150\) kJ/mol) to prove every method recovers the correct value.

```bash
# Run the full 511-test suite (requires display for GUI tests)
xvfb-run -a pytest tests/ -v
```

---

<details>
<summary><b>🛠️ Troubleshooting (Click to expand)</b></summary>

### `attempted relative import with no known parent package`
**Cause:** You ran `python src/isokinetics/main.py` directly. Python packages use relative imports which only work when executed via the root script.
**Fix:** Use `python run.py` or `python -m isokinetics`.

### Windows: NumPy Compilation Error
**Cause:** You are on an older Python version trying to install `numpy==1.26.4`.
**Fix:** This repo is pinned to `numpy==2.1.3` which includes pre-built wheels for Python 3.13. Ensure you are using `requirements.txt`.

### `invalid command name "check_dpi_scaling"`
**Cause:** A Tkinter window destruction race condition.
**Fix:** Already patched in v1.6.1. Ensure your `_tk_utils.py` cancels pending `after()` callbacks on window close.
</details>

---

## 📜 License & Citation
Distributed under the **MIT License**. See `LICENSE` for details.

If you use this software in your research, please cite the GitHub repository:
> Oukil, K. (2026). *Isoconversional Kinetics Analyzer* (v2.1.1) [Computer software]. https://github.com/khadev/Isoconversional-Kinetics-Analyzer
