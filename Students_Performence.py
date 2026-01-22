# Importing Necessary Libraries
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error, root_mean_squared_error

# Loading the Dataset
df = pd.read_csv('Dataset/StudentsPerformance.csv')
print(df.head())

# Model Evaluation
def model_evaluation(model, X_train, y_train, X_test, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"R2 Score: {r2_score(y_test, y_pred)}")
    print(f"Mean Absolute Error: {mean_absolute_error(y_test, y_pred)}")
    print(f"Mean Squared Error: {mean_squared_error(y_test, y_pred)}")
    print(f"Root Mean Squared Error: {root_mean_squared_error(y_test, y_pred)}")

# Checking the values of each column
total = 0
for col in df.columns:
    total += 1
    print(f"Column Name: {col}")
    print(df[col].value_counts())
    print(df[col].value_counts().sum())
    print(df[col].isnull().sum())
print(f"Total Columns: {total}")

# Data Preprocessing
le = LabelEncoder()
df['parental level of education'] = le.fit_transform(df['parental level of education'])
print(df.head())
ohe_col = ['gender', 'race/ethnicity', 'lunch', 'test preparation course']
df = pd.get_dummies(df, columns=ohe_col, drop_first=True)
df = df.astype({col: 'int' for col in df.select_dtypes('bool').columns})
scaler = StandardScaler()
scale_cols = ['math score', 'reading score', 'writing score']
for col in scale_cols:
    df[col] = scaler.fit_transform(df[[col]])
print(df.columns)

# Splitting up the Dataset to Training Set and Testing Set
model_1 = DecisionTreeRegressor()
model_2 = RandomForestRegressor()
df['average'] = (df['math score'] + df['reading score'] + df['writing score']) / 3
print(df.head())
X = df[['gender_male', 'test preparation course_none', 'lunch_standard', 'race/ethnicity_group B', 'race/ethnicity_group C', 'race/ethnicity_group D', 'race/ethnicity_group E', 'parental level of education', 'math score', 'reading score', 'writing score']]
y = df['average']
print(df)
X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.8, random_state=42)

# Fit Decision Tree
model_1.fit(X_train, y_train)

# Fit Random Forest
model_2.fit(X_train, y_train)

# Get Features Importance
feat_importance_1 = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': model_1.feature_importances_
}).sort_values(by='Importance', ascending=False)

feat_importance_2 = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': model_2.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("Feature Importance for Decision Tree Regressor:")
print(feat_importance_1)
print("\nFeature Importance for Random Forest Regressor:")
print(feat_importance_2)

# Evaluating Both Models
print("Evaluating Decision Tree Regressor Model:")
model_evaluation(model_1, X_train, y_train, X_test, y_test)
print("\nEvaluating Random Forest Regressor Model:")
model_evaluation(model_2, X_train, y_train, X_test, y_test)