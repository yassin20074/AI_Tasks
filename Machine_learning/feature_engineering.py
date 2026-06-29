import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler

from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import f_regression

 
# Load Dataset
 

df = pd.read_csv("data/cleaned_data.csv")

print(df.head())

 
# Label Encoding
 

label_encoder = LabelEncoder()

if "Gender" in df.columns:
    df["Gender"] = label_encoder.fit_transform(df["Gender"])

 
# One Hot Encoding
 

categorical_columns = df.select_dtypes(include="object").columns

df = pd.get_dummies(
    df,
    columns=categorical_columns,
    drop_first=True
)

 
# Standard Scaling
 

numeric_columns = df.select_dtypes(include="number").columns

scaler = StandardScaler()

df[numeric_columns] = scaler.fit_transform(
    df[numeric_columns]
)

 
# MinMax Scaling
 

minmax = MinMaxScaler()

scaled_data = minmax.fit_transform(
    df[numeric_columns]
)

scaled_df = pd.DataFrame(
    scaled_data,
    columns=numeric_columns
)

 
# Feature Selection
 

target = "Salary"

if target in scaled_df.columns:

    X = scaled_df.drop(columns=[target])

    y = scaled_df[target]

    selector = SelectKBest(
        score_func=f_regression,
        k=5
    )

    X_selected = selector.fit_transform(X, y)

    selected_features = X.columns[
        selector.get_support()
    ]

    print("Selected Features")

    print(selected_features)

print("Feature Engineering Finished")