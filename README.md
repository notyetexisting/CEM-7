# CEM 0.1: Advanced Demographic & Economic Evolutionary Model

CEM 0.1 is an advanced simulation framework designed to explore long-term demographic trajectories and their systemic consequences. It evolves from the CEM-7 model into a full-featured desktop application with an improved Age-Cohort Component Model (ACCM) and flexible driver integration.

## Core Components

1. **Age-Cohort Component Model (ACCM)**: Moving beyond simple growth rates, CEM 0.1 tracks 101 distinct age cohorts, allowing for realistic modeling of aging societies and dependency ratios.
2. **Modular Drivers**:
   - **Cultural Shift (H)**: Logistic modeling of demographic-impacting social trends.
   - **Technology Adoption (ART)**: Time-series forecasting of reproductive technology efficacy.
   - **Economic Feedback**: Dynamic scaling of technology and social services based on labor force stability.

## Key Features

- **Advanced Demographic Engine**: Implements the Age-Cohort Component Model (ACCM), tracking population by single-year age groups (0-100+).
- **Economic Integration**: Models the link between demographic shifts, labor force participation, and economic health.
- **Flexible Driver System**: Easily define and modify factors that influence fertility, mortality, and technology adoption.
- **Desktop GUI**: A user-friendly interface built with Tkinter and Matplotlib for real-time simulation and visualization.
- **Statistical Analysis**: Track key indicators like dependency ratios, labor force size, and economic cascades.

## Quickstart

### Installation

Ensure you have the required dependencies:
```bash
pip install numpy pandas matplotlib statsmodels
```

### Running the Application

To launch the desktop interface:
```bash
python -m cem_0_1.main
```

## How It Works

1.  **Demographic Transitions**: Every year, the model applies age-specific mortality rates and advances each cohort.
2.  **Fertility Modeling**: Births are calculated based on age-specific fertility rates, modified by cultural factors (H-factor) and technological solutions (ART).
3.  **Economic Feedback**: The labor force (ages 18-65) drives economic health. Rapid population decline or high dependency ratios can trigger economic stress, which in turn reduces the effectiveness of technological interventions.
4.  **Drivers**:
    - **H-Factor**: Models cultural shifts using a logistic growth curve.
    - **Economic Driver**: Monitors population growth and adjusts economic health.
    - **Technology Driver**: Simulates the rollout of ART, influenced by the economy.

## Configuration

In the GUI sidebar, you can adjust:
- **Initial Population**: Starting world population.
- **Simulation Years**: Duration of the simulation.
- **H-Midpoint/Growth**: Control the timing and speed of cultural shifts.
- **Economic Sensitivity**: How strongly the economy reacts to population decline.
- **Technology Growth**: The rate of ART development.

## Vision

To provide a robust tool for researchers and policymakers to visualize the complex interplay between culture, technology, and the economy in an aging world.

---
*Developed as part of the CEM Evolution Project.*
