# Insurance Risk Analytics – ACIS
 
End-to-end insurance claim analysis, hypothesis testing, and predictive modeling for risk-based pricing.

## Business Context
AlphaCare Insurance Solutions (ACIS) is preparing for an aggressive growth phase in the South African auto-insurance market. This project uses 18 months of historical claim data (Feb 2014 – Aug 2015) to:

- Identify low-risk customer segments
- Statistically validate risk drivers (province, zip code, gender)
- Build predictive models for claim severity and probability
- Propose a dynamic, risk-based pricing framework

## Project Structure
- `data/` : raw & processed data (tracked by DVC, not Git)
- `notebooks/` : EDA, hypothesis testing, modeling notebooks
- `src/` : reusable Python modules
- `tests/` : unit tests
- `reports/` : final report
- `.github/workflows/` : CI/CD pipeline

## Setup & Installation
```bash
git clone <repo-url>
cd insurance-risk-analytics
pip install -r requirements.txt
```

## Data Versioning with DVC

The dataset is tracked with DVC. To pull the data and reproduce the cleaned version:

# Install DVC if you haven't
pip install dvc

# Pull the raw data and cleaned data from the remote
dvc pull

# (Optional) Reproduce the pipeline
dvc repro