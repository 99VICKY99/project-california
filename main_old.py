import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score


# 1. load the dataset
housing=pd.read_csv("housing.csv")

# 2. create a stratified test set
housing["income_cat"]=pd.cut(housing["median_income"],
                             bins=[0.,1.5,3.0,4.5,6.0,np.inf],
                             labels=[1,2,3,4,5])
split=StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)

for train_index,test_index in split.split(housing,housing["income_cat"]):
    strat_train_set=housing.loc[train_index].drop("income_cat",axis=1)
    strat_test_set=housing.loc[test_index].drop("income_cat",axis=1)
    
# we will work on the copy of training set
housing=strat_train_set.copy() 

#3. separate features and labels
housing_labels=housing["median_house_value"].copy()
housing=housing.drop("median_house_value",axis=1)

#print(housing.head())    


#4. Separate numerical and categorical columns
num_attributes=housing.drop("ocean_proximity",axis=1).columns.tolist() 
cat_attributes=["ocean_proximity"]

#5 . Lets make the pipelines
# numerical pipeline
num_pipeline=Pipeline([
    ('imputer',SimpleImputer(strategy="median")),
    ('scaler',StandardScaler())
])

#for categorical attributes
cat_pipeline=Pipeline([
    ("onehot",OneHotEncoder(handle_unknown="ignore") )
])

#construct the full pipeline    
full_pipeline=ColumnTransformer([
    ("num",num_pipeline,num_attributes),
    ("cat",cat_pipeline,cat_attributes)
])

#6 TRansform the data
housing_prepared=full_pipeline.fit_transform(housing)

print(housing_prepared[:5])
 
 
 
 #7. Train the models

#linear regression model
lin_reg=LinearRegression()
lin_reg.fit(housing_prepared,housing_labels)
lin_preds=lin_reg.predict(housing_prepared)
#lin_rmse=root_mean_squared_error(housing_labels,lin_preds) 
#print("Linear Regression RMSE:",lin_rmse)
lin_rmses=-cross_val_score(lin_reg,housing_prepared,housing_labels,scoring="neg_root_mean_squared_error",cv=10)
print(pd.Series(lin_rmses).describe())


#Decision Tree model
tree_reg=DecisionTreeRegressor()
tree_reg.fit(housing_prepared,housing_labels)
tree_preds=tree_reg.predict(housing_prepared)
#tree_rmse=root_mean_squared_error(housing_labels,tree_preds)
tree_rmses=-cross_val_score(tree_reg,housing_prepared,housing_labels,scoring="neg_root_mean_squared_error",cv=10)
#print("Decision Tree RMSE:",tree_rmses)  
print(pd.Series(tree_rmses).describe())


#Random Forest model
forest_reg=RandomForestRegressor()
forest_reg.fit(housing_prepared,housing_labels)
forest_preds=forest_reg.predict(housing_prepared)
#forest_rmse=root_mean_squared_error(housing_labels,forest_preds)
#print("Random Forest RMSE:",forest_rmse)
forest_rmses=-cross_val_score(forest_reg,housing_prepared,housing_labels,scoring="neg_root_mean_squared_error",cv=10)
print(pd.Series(forest_rmses).describe())