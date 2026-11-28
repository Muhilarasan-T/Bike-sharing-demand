"""Train a reproducible deployment pipeline from Dataset.csv."""
import os, json
from datetime import datetime
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_csv(os.path.join(BASE, 'Dataset.csv'))
df = df.replace(r'^\s*\?\s*$', np.nan, regex=True).replace(r'^\s*$', np.nan, regex=True)
df['dteday'] = pd.to_datetime(df['dteday'], format='%d-%m-%Y', errors='coerce')
for col in ['instant','yr','mnth','hr','weekday','temp','atemp','hum','windspeed','casual','registered','cnt']:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.drop_duplicates().dropna(subset=['cnt','dteday']).copy()
df['year_from_date'] = df['dteday'].dt.year
df['month_from_date'] = df['dteday'].dt.month
df['day_of_month'] = df['dteday'].dt.day
df['day_of_week_from_date'] = df['dteday'].dt.dayofweek
df['is_weekend'] = (df['day_of_week_from_date'] >= 5).astype(int)
df['year_feature'] = df['year_from_date'].fillna(df['yr'])
df['month_feature'] = df['month_from_date'].fillna(df['mnth'])
for col in ['holiday','workingday','season','weathersit']:
    df[col] = df[col].astype('string').str.strip()
features = ['season','holiday','workingday','weathersit','hr','weekday','temp','atemp','hum','windspeed','year_feature','month_feature','day_of_month','day_of_week_from_date','is_weekend']
model_df = df.sort_values(['dteday','hr']).copy()
X, y = model_df[features].copy(), model_df['cnt'].astype(float)
for col in X.select_dtypes(include=['object','string','category']).columns:
    X[col] = X[col].astype(object).where(X[col].notna(), np.nan)
split = int(len(X)*0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]
cat = X_train.select_dtypes(include=['object','string','category']).columns.tolist()
num = [c for c in X_train.columns if c not in cat]
pre = ColumnTransformer([('numeric',SimpleImputer(strategy='median'),num),('categorical',Pipeline([('imputer',SimpleImputer(strategy='most_frequent')),('onehot',OneHotEncoder(handle_unknown='ignore'))]),cat)])
model = Pipeline([('preprocessor',pre),('model',RandomForestRegressor(n_estimators=80,random_state=42,n_jobs=-1,max_features=0.9,min_samples_leaf=2))])
model.fit(X_train,y_train)
pred = model.predict(X_test)
mse = mean_squared_error(y_test,pred)
metrics = {'MAE':float(mean_absolute_error(y_test,pred)),'MSE':float(mse),'RMSE':float(np.sqrt(mse)),'R2':float(r2_score(y_test,pred))}
out=os.path.join(BASE,'deployment_artifacts'); os.makedirs(out,exist_ok=True)
joblib.dump(model,os.path.join(out,'bike_demand_model.joblib'))
with open(os.path.join(out,'feature_columns.json'),'w') as f: json.dump(features,f,indent=2)
with open(os.path.join(out,'model_metrics.json'),'w') as f: json.dump({'selected_model':'Random Forest Regressor (deployment starter model)','test_metrics':metrics,'test_period_start':str(model_df['dteday'].iloc[split].date()),'test_period_end':str(model_df['dteday'].iloc[-1].date()),'saved_at':datetime.now().isoformat()},f,indent=2)
print(json.dumps(metrics,indent=2))
# Smoke test one prediction
assert np.isfinite(model.predict(X_test.iloc[[0]])[0])
print('Artifact smoke test passed; test rows:',len(X_test))
