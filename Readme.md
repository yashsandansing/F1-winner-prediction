# F1 Winner Prediction

A machine learning project that predicts Formula 1 race winners using historical race and driver data. This repository contains data preprocessing pipelines and notebooks implementing various classification models—
    
    Logistic Regression, 
    K-Nearest Neighbors, 
    XGBoost, 
    Neural Networks, and 
    Random Forest—
to compare performance and identify the best predictor.

## Repository Structure

```
f1-winner-prediction/
├── Data Cleaning.ipynb             # Merge datasets & clean data
├── logistic_regression.ipynb       # Logistic Regression baseline & tuning
├── KNN.ipynb                       # K-Nearest Neighbors model & tuning
├── xgb.ipynb                       # XGBoost model & tuning
├── nn.ipynb                        # Neural Network model & tuning
├── Random_Forest_Classifier.ipynb  # Random Forest model & tuning
└── initial_cleaned_winner_data.csv # Preprocessed data ready for modeling
```

## Getting Started

### Prerequisites

- Python 3.8+
- Jupyter Notebook
- Recommended packages:  
  ```
  pandas
  numpy
  scikit-learn
  xgboost
  pytorch
  matplotlib
  seaborn
  ```

Install dependencies with:
```bash
pip install -r requirements.txt
```

### Data

- **`initial_cleaned_winner_data.csv`**  
  Contains merged historical race, driver, and team statistics with one-hot and label-encoded features. Used by all modeling notebooks.

## Notebooks

1. **Data Cleaning.ipynb**  
   - Merges multiple CSVs (race results, driver standings, constructor standings).  
   - Cleans missing values, encodes categorical features, and exports `initial_cleaned_winner_data.csv`.

2. **logistic_regression.ipynb**  
   - Establishes a baseline with Logistic Regression.  
   - Selects features (e.g., driver points, lap counts) and splits data by season for train/test.  
   - Applies GridSearchCV to optimize recall, achieving 0.77 recall at 0.94 accuracy.

3. **KNN.ipynb**  
   - Implements K-Nearest Neighbors with feature selection via correlation analysis.  
   - Tunes `n_neighbors`, `weights`, and `metric` with GridSearchCV to maximize recall, improving from 0.50 to 0.53.

4. **xgb.ipynb**  
   - Trains an XGBoost classifier.  
   - Optimizes hyperparameters (`n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`) via GridSearchCV, achieving 0.78 recall and 0.85 PR-AUC.

5. **nn.ipynb**  
   - Builds a feedforward neural network with up to five hidden layers.  
   - Uses the Adam optimizer and binary cross-entropy loss.  
   - Improves recall from 0.54 to 0.69 through deeper architectures.

6. **Random_Forest_Classifier.ipynb**  
   - Applies a Random Forest classifier with stratified splits by season.  
   - Uses RandomizedSearchCV (200 iterations) optimizing for recall.  
   - Tunes tree-based parameters to reach 0.69 recall at 0.94 accuracy.

## Usage

1. **Data preparation**  
   Launch and run **Data Cleaning.ipynb** to regenerate `initial_cleaned_winner_data.csv`.

2. **Model training & evaluation**  
   Open any model notebook (e.g., **xgb.ipynb**), run all cells to reproduce results and plots.

3. **Comparison & deployment**  
   Compare recall and precision–recall metrics across notebooks to select the best model (XGBoost achieved highest recall). Integrate chosen model into your application or API.

## Results

- **Best model:** XGBoost (Recall 0.78, PR-AUC 0.85)  
- **Baseline performance:** Dummy classifier at 4% accuracy, Logistic Regression at Recall 0.77  
- **Model ranking by recall:**  
  1. XGBoost (0.78)  
  2. Neural Network (0.69)  
  3. Random Forest (0.69)  
  4. KNN (0.53)  
  5. Logistic Regression (0.77 baseline)  
