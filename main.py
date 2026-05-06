import pandas as pd
import numpy as np
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_selection import SelectFromModel
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor, 
                              ExtraTreesRegressor, AdaBoostRegressor, StackingRegressor)
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor

url = "./COCOMO-81.csv"
df = pd.read_csv(url)

df = df.dropna()

possible_targets = ['actual', 'Effort', 'effort', 'Actual_Effort', 'adj_effort']
target_col = next((c for c in possible_targets if c in df.columns), None)

if target_col is None:
    target_col = df.columns[-1]
    print(f"Không tìm thấy từ khóa quen thuộc, chọn cột cuối cùng: '{target_col}'")

cols_to_drop = [target_col, 'id', 'projectid', 'num', 'idProject']
X = df.drop(columns=[c for c in cols_to_drop if c in df.columns], errors='ignore')
y = df[target_col]
y_log = np.log1p(y)

numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object']).columns.tolist()
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# Feature Selection dùng Random Forest như bài báo đề cập
feature_selection = SelectFromModel(
    RandomForestRegressor(n_estimators=100, random_state=42), 
    threshold="median"
)

models = {
    # Solo Models
    'LR (Solo)': LinearRegression(),
    'SVR (Solo)': SVR(kernel='rbf'),
    'DT (Solo)': DecisionTreeRegressor(random_state=42),
    'KNN (Solo)': KNeighborsRegressor(),
    'ANN (Solo)': MLPRegressor(tol=1e-3, max_iter=2000, random_state=42),
    # Ensemble Models
    'RF (Ensemble)': RandomForestRegressor(n_estimators=300, random_state=42),
    'ExtraTrees (Ensemble)': ExtraTreesRegressor(n_estimators=300, random_state=42),
    'GB (Ensemble)': GradientBoostingRegressor(random_state=42),
    'AdaBoost (Ensemble)': AdaBoostRegressor(n_estimators=100, random_state=42),
    'Stacking (Ensemble)': StackingRegressor(
        estimators=[('rf', RandomForestRegressor()), ('gb', GradientBoostingRegressor())],
        final_estimator=GradientBoostingRegressor()
    )
}

results = []
metrics = ['neg_mean_absolute_error', 'neg_root_mean_squared_error', 'r2']

print(f"Đang chạy thực nghiệm trên {len(df)} dự án...\n")

for name, model in models.items():
    clf = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('feature_selection', feature_selection),
        ('regressor', model)
    ])
    
    cv_results = cross_validate(clf, X, y_log, cv=5, scoring=metrics)
    
    results.append({
        'Model': name,
        'MAE': -cv_results['test_neg_mean_absolute_error'].mean(),
        'RMSE': -cv_results['test_neg_root_mean_squared_error'].mean(),
        'R2': cv_results['test_r2'].mean()
    })

df_results = pd.DataFrame(results).sort_values(by='MAE')
print(df_results.to_string(index=False))
