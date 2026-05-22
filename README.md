# Applying Machine Learning to Professional Soccer Player Market Values

This repository contains an exploratory machine learning project completed for PSYC 540, an engineering psychology course. The project examines whether player performance, demographics, team, position, and competition context can be used to estimate professional soccer player market values.

The analysis is intentionally exploratory. It uses linear regression as an interpretable baseline rather than a production-grade valuation model.

## Project Structure

```text
.
├── data/
│   ├── final_ML_data.csv
│   └── LeagueData_MarketValues_Gameplay_Demographics.csv
├── docs/
│   └── OLS Regression Results.docx
├── results/
│   └── FINAL_RESULTS_original.csv
├── model.py
├── requirements.txt
└── README.md
```

## Data

The modeling dataset is `data/final_ML_data.csv`. It contains 2,457 player rows and includes:

- Player context: nation, position, squad, competition
- Demographic data: age
- Gameplay statistics: appearances, starts, minutes, goals, assists, expected goals, expected assisted goals
- Target variable: `Market_Values`

The broader merged dataset is included as `data/LeagueData_MarketValues_Gameplay_Demographics.csv`.

See `DATA_NOTES.md` for source and usage notes.

## Model

`model.py` trains a linear regression model using:

- One-hot encoded categorical features
- A log transform of `Market_Values`
- An 80/20 train-test split
- A fixed random seed for reproducibility

The script writes:

- `results/predictions.csv`
- `results/metrics.txt`
- `results/ols_summary.txt`

Metrics are calculated on the original market-value scale after reversing the log transform.

## How to Run

Create and activate a virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the model:

```bash
python model.py
```

## Limitations

This project was developed for coursework and should be interpreted as exploratory analysis. Important limitations include:

- Market values may reflect subjective, commercial, and transfer-market factors not captured in gameplay statistics.
- One-hot encoding team, competition, nation, and position creates many sparse features.
- A linear model provides interpretability but may underfit nonlinear relationships.
- The analysis depends on historical data availability and source quality.

## License

No license has been selected yet. Add one before making the repository public if you want to define reuse permissions.
