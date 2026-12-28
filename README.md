# Used Car Price Prediction using Random Forest Regressor

## Problem statement
Used car prices in India vary widely, so sellers risk overpricing or underpricing. This project estimates a fair `selling_price` from a car's specifications and usage.

## Dataset
`data/cardekho_imputated.csv`: 15,411 cars with brand, model, age, kilometres driven, seller type, fuel type, transmission, mileage, engine, max power, seats and selling price. It has no missing values.

## Workflow
```mermaid
flowchart TD
    A[Load data] --> B[EDA]
    B --> C[80/20 split]
    C --> D[Target and one-hot encoding, scaling]
    D --> E[Compare 6 models]
    E --> F[Tune Random Forest]
    F --> G[Feature importance and SHAP]
    G --> H[Price prediction function]
```

## Results
| Model | Test R² | Test MAE (₹) | Test RMSE (₹) |
|---|---|---|---|
| Random Forest (default) | 0.947 | 94,584 | 200,218 |
| Decision Tree | 0.904 | 119,888 | 268,371 |
| K-Neighbors | 0.891 | 110,475 | 286,471 |
| Linear, Lasso, Ridge | 0.760 | about 196,750 | about 425,140 |
| **Random Forest (tuned)** | **0.950** | **91,479** | **194,340** |

Best settings: `n_estimators=500`, `max_depth=15`, `max_features=7`, `min_samples_split=2` (cross-validation R² 0.904).

![Feature importance](images/feature_importance.png)
![SHAP values](images/shap_beeswarm.png)

## Project files
| File | Purpose |
|---|---|
| `used_car_price_prediction.ipynb` | Full analysis |
| `preprocessing.py` | Encoding and scaling |
| `tune.py` | Hyperparameter search |
| `hyperparameter_search_results.csv` | Scores of the 50 candidates |
| `models/` | Trained model (compressed), scaler, mappings, column list |

## How to run
```bash
pip install -r requirements.txt
jupyter notebook used_car_price_prediction.ipynb
```

## Limitations
Prices are listing prices, the data has no car condition or location, and 167 duplicate rows were kept, which may make test scores slightly optimistic.

## Tech stack
Python, pandas, NumPy, Matplotlib, Seaborn, scikit-learn, SHAP, joblib, Jupyter
