
import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Data
data = {
    "Age": [22, 25, 30, 35, 40, 28, 45, 32],
    "Salary": [20000, 25000, np.nan, 45000, 60000, 30000, 70000, 40000],
    "City": ["Delhi", "Mumbai", "Jaipur", "Delhi", "Mumbai", np.nan, "Jaipur", "Delhi"],
    "Purchased": [0, 1, 0, 1, 1, 0, 1, 0]
}

df = pd.DataFrame(data)

# Features and Target
X = df.drop("Purchased", axis=1)
y = df["Purchased"]

# Columns
num_columns = ["Age", "Salary"]
cat_columns = ["City"]

# Numerical Pipeline
num_pip = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical Pipeline
cat_pip = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Column Transformer
column_tr = ColumnTransformer(transformers=[
    ("f1", num_pip, num_columns),
    ("f2", cat_pip, cat_columns)
], remainder="passthrough")

# Transform Data
transformed_data = column_tr.fit_transform(X)

# Get Column Names
column_names = column_tr.get_feature_names_out()

# Create DataFrame
new_df = pd.DataFrame(
    transformed_data,
    columns=column_names,
    index=X.index
)

print(new_df)
