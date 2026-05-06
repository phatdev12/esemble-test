import pandas as pd
import numpy as np
from sklearn.model_selection import cross_validate, RepeatedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler, OneHotEncoder, PolynomialFeatures
from sklearn.feature_selection import SelectFromModel, SelectKBest, f_regression
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor, 
                              ExtraTreesRegressor, AdaBoostRegressor, StackingRegressor,
                              HistGradientBoostingRegressor, VotingRegressor)
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score
import argparse
import logging

# Configure logging to show progress and results
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def mmre_score(y_true, y_pred):
    """
    Calculates Mean Magnitude of Relative Error (MMRE).
    MMRE is a common metric in software effort estimation.
    """
    y_true = np.where(y_true <= 0, 1e-7, y_true)
    y_pred = np.maximum(y_pred, 1e-7)
    return np.mean(np.abs(y_true - y_pred) / y_true)

def rmse_score(y_true, y_pred):
    """Calculates Root Mean Squared Error (RMSE) on the original scale."""
    return np.sqrt(mean_squared_error(y_true, y_pred))

def load_data(url: str, possible_targets: list) -> tuple[pd.DataFrame, pd.Series, str]:
    """
    Loads dataset, handles missing values, and identifies the target effort column.
    """
    logging.info(f"Loading data from {url}")
    df = pd.read_csv(url)
    
    # Replace common placeholder for missing values and drop them
    df = df.replace(['NA', 'nan', ' '], np.nan)
    df = df.dropna()

    target_col = next((c for c in possible_targets if c in df.columns), None)

    if target_col is None:
        if df.empty:
            raise ValueError("DataFrame is empty, cannot proceed.")
        target_col = df.columns[-1]
        logging.warning(f"Target column not found in {possible_targets}. Using '{target_col}'")
    else:
        logging.info(f"Using target column: '{target_col}'")

    # Filter out ID and non-predictive columns
    cols_to_drop = [target_col, 'id', 'projectid', 'num', 'idProject', 'Project', 'project']
    X = df.drop(columns=[c for c in cols_to_drop if c in df.columns.str.lower()], errors='ignore')
    y = df[target_col].astype(float)
    
    return X, y, target_col

def create_preprocessing_pipeline(X: pd.DataFrame, random_state: int):
    """
    Creates a robust preprocessing and feature engineering pipeline.
    - RobustScaler handles outliers in software metrics.
    - PolynomialFeatures (interactions) captures complex relationships.
    - SelectKBest and SelectFromModel refine the feature set.
    """
    numeric_features = X.select_dtypes(include=['int64', 'float64', 'bool']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='passthrough'
    )

    # Feature engineering: Interaction features followed by dual-stage selection
    fe_pipeline = Pipeline(steps=[
        ('poly', PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)),
        ('select_k', SelectKBest(score_func=f_regression, k='all')),
        ('select_model', SelectFromModel(ExtraTreesRegressor(n_estimators=100, random_state=random_state), threshold="median"))
    ])

    return preprocessor, fe_pipeline

def get_ensemble_models(random_state: int) -> dict:
    """
    Defines a set of high-performing and robust regression models.
    Includes ensembles (Stacking, Voting) and individual robust models.
    """
    # Base learners for ensembles
    base_et = ExtraTreesRegressor(n_estimators=300, max_features='sqrt', random_state=random_state)
    base_gb = GradientBoostingRegressor(n_estimators=300, learning_rate=0.03, max_depth=4, subsample=0.8, random_state=random_state)
    base_rf = RandomForestRegressor(n_estimators=300, max_features='sqrt', random_state=random_state)
    base_svr = SVR(kernel='rbf', C=100.0, epsilon=0.01)

    models = {
        'SVR (Robust)': base_svr,
        'KNN (Distance)': KNeighborsRegressor(n_neighbors=3, weights='distance'),
        'Random Forest': base_rf,
        'Extra Trees': base_et,
        'Gradient Boosting': base_gb,
        'Hist Gradient Boosting': HistGradientBoostingRegressor(max_iter=300, learning_rate=0.03, max_depth=4, random_state=random_state),
        'AdaBoost': AdaBoostRegressor(n_estimators=200, random_state=random_state),
        'Voting Ensembe': VotingRegressor(
            estimators=[('et', base_et), ('gb', base_gb), ('rf', base_rf)]
        ),
        'Stacking (Huber)': StackingRegressor(
            estimators=[('et', base_et), ('gb', base_gb), ('svr', base_svr)],
            final_estimator=HuberRegressor(),
            cv=5
        )
    }
    return models

def evaluate_models(X: pd.DataFrame, y: pd.Series, preprocessor, fe_pipeline, models: dict, cv_folds: int, cv_repeats: int) -> pd.DataFrame:
    """
    Evaluates models using Repeated K-Fold cross-validation.
    Crucially, evaluates on the original scale using TransformedTargetRegressor.
    """
    results = []
    
    scoring = {
        'MAE': make_scorer(mean_absolute_error, greater_is_better=False),
        'RMSE': make_scorer(rmse_score, greater_is_better=False),
        'R2': make_scorer(r2_score),
        'MMRE': make_scorer(mmre_score, greater_is_better=False)
    }

    cv = RepeatedKFold(n_splits=cv_folds, n_repeats=cv_repeats, random_state=42)
    
    logging.info(f"Evaluating {len(models)} models with {cv_folds}-fold Repeated CV ({cv_repeats} repeats)...")

    for name, model in models.items():
        # Models are trained on log-transformed data but evaluated on original scale
        wrapped_model = TransformedTargetRegressor(
            regressor=model,
            func=np.log1p,
            inverse_func=np.expm1
        )

        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('feature_engineering', fe_pipeline),
            ('regressor', wrapped_model)
        ])
        
        cv_results = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        
        results.append({
            'Model': name,
            'MAE': -np.nanmean(cv_results['test_MAE']),
            'RMSE': -np.nanmean(cv_results['test_RMSE']),
            'R2': np.nanmean(cv_results['test_R2']),
            'MMRE': -np.nanmean(cv_results['test_MMRE'])
        })
        logging.info(f"Finished {name}: MAE={results[-1]['MAE']:.2f}, R2={results[-1]['R2']:.3f}, MMRE={results[-1]['MMRE']:.3f}")

    return pd.DataFrame(results)

def main():
    parser = argparse.ArgumentParser(description="Improve software effort estimation models.")
    parser.add_argument('--data_url', type=str, default="./COCOMO-81.csv", help="Dataset CSV path.")
    parser.add_argument('--cv_folds', type=int, default=5, help="CV folds.")
    parser.add_argument('--cv_repeats', type=int, default=3, help="CV repeats.")
    args = parser.parse_args()

    # Common keywords for software effort/cost
    possible_targets = ['actual', 'Effort', 'effort', 'Actual_Effort', 'adj_effort', 'TotalUFP']
    random_state = 42

    try:
        X, y, target_col = load_data(args.data_url, possible_targets)
        preprocessor, fe_pipeline = create_preprocessing_pipeline(X, random_state)
        models = get_ensemble_models(random_state)
        
        df_results = evaluate_models(X, y, preprocessor, fe_pipeline, models, args.cv_folds, args.cv_repeats)

        print(f"\n--- Final Improved Results for {args.data_url} (Sorted by MMRE) ---")
        print(df_results.sort_values(by='MMRE').to_string(index=False))
        print("\nNote: Metrics are calculated on the original scale (actual values).")

    except Exception as e:
        logging.error(f"Error during execution: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
