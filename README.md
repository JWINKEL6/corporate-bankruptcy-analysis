# Corporate Bankruptcy Risk Analysis

**[Launch Interactive Risk Screening Application](https://jwinkel6.github.io/corporate-bankruptcy-analysis/)**

## Project Overview

This project examines whether financial statement data can help identify U.S. public companies experiencing financial distress.

The objective is to develop a financial screening tool that helps analysts identify companies requiring further review, rather than predict bankruptcy with certainty.

## Dataset

- Source: American Corporate Bankruptcy Dataset (Lombardo et al., 2022)
- Coverage: NYSE and NASDAQ companies, 1999–2018
- Original observations: 78,682
- Cleaned observations: 78,480
- Unique companies after cleaning: 8,969

[Original Dataset](https://github.com/sowide/bankruptcy_dataset)

## Data Preparation and Methodology

- Identified financial scaling errors and inconsistencies in the source column definitions.
- Applied accounting identities to infer financial column definitions and validate corrections.
- Removed 202 records that failed validation.
- Constructed 11 financial features covering profitability, liquidity, leverage, operating efficiency, market valuation, and company size.
- Conducted exploratory financial analysis and statistical comparisons.
- Separated training and testing data by company to prevent data leakage between records from the same company.
- Applied training-based outlier treatment, feature scaling, and class-weighted logistic regression.

## Model Performance

| Model | Accuracy | ROC-AUC | Recall | Precision |
|---|---:|---:|---:|---:|
| Always-alive baseline | 93.4% | 0.500 | 0.0% | 0.0% |
| Altman Z-score | 65.4% | 0.610 | 52.3% | 10.0% |
| Logistic regression | 68.0% | 0.651 | 51.7% | 10.7% |

Logistic regression achieved the highest ROC-AUC, although its overall ability to distinguish failed companies remained modest.

Accuracy alone was misleading because only approximately 6.6% of observations belonged to companies that eventually failed.

## Key Findings

- Failed companies generally exhibited lower profitability, higher leverage, and weaker market valuations relative to liabilities.
- Financial ratios deteriorated as failed companies approached their final reported year.
- Market value relative to liabilities and long-term debt were important variables in the logistic regression model.
- The model identified approximately half of failed observations but generated a substantial number of false positives.

The results support using financial ratios to prioritize further financial review rather than make standalone bankruptcy decisions.

## Interactive Risk Screening Application

The final logistic regression model was incorporated into an interactive web application using Python, HTML, CSS, and JavaScript.

The application allows users to:

- Adjust financial ratios and industry classifications.
- Generate real-time risk scores.
- Examine the factors contributing to individual predictions.
- Explore historical company examples.
- Adjust the classification threshold and evaluate the trade-off between recall and false positives.

Predictions are calculated directly in the browser without requiring a dedicated backend server.

## Technologies

- Python
- pandas and NumPy
- scikit-learn
- Matplotlib and Seaborn
- SciPy
- Jupyter Notebook
- HTML, CSS, and JavaScript
- GitHub

## Repository Contents

| File | Description |
|---|---|
| Bankruptcy_Analysis_Notebook.ipynb | Data preparation, exploratory analysis, and predictive modeling |
| bankruptcy_risk_app.py | Model training and application generation |
| index.html | Interactive risk screening application |
| requirements.txt | Python package versions |

## Running the Project

The original analysis was executed using Python 3.15.2 on macOS in Visual Studio Code.

1. Clone or download this repository.
2. Install the required dependencies using `python3 -m pip install -r requirements.txt`.
3. Obtain the original dataset from the linked source and place `american_bankruptcy_dataset.csv` in the project directory.
4. Run the analysis notebook to prepare the cleaned dataset and evaluate the models.
5. With `bankruptcy_clean.csv` in the project directory, run `python3 bankruptcy_risk_app.py`.
6. Open the generated HTML file in a web browser.

Results may vary across computing environments. Reproduction in a fresh environment has not yet been independently verified.

## Limitations

- The dataset identifies eventual company failure rather than bankruptcy within a specific prediction window.
- The historical sample may not reflect current economic conditions.
- Inferred financial column definitions were not independently verified against the original Compustat records.
- Model scores are not calibrated bankruptcy probabilities.
- Model evaluation used held-out companies rather than a separate future time period.

## AI Assistance

Claude assisted with identifying and correcting source data issues, developing the original analysis code, and generating the interactive application.

ChatGPT assisted with reorganizing and simplifying the notebook, visualizations, written report, and project documentation.

## References

- Altman, E. I. (1968). Financial ratios, discriminant analysis and the prediction of corporate bankruptcy. https://doi.org/10.1111/j.1540-6261.1968.tb00843.x
- Lombardo et al. (2022). Machine learning for bankruptcy prediction in the American stock market: Dataset and benchmarks. https://doi.org/10.3390/fi14080244

## Author

Jack Winkel

Bachelor's in Business Administration – Finance

Master of Science in Analytics – In Progress

Grand View University

