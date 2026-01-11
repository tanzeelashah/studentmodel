import  pandas as pd
import numpy as np
import matplotlib as plt
df = pd.read_csv('studentdata.csv').drop(columns=['gender','Religion'])
# print(df.head())
df['placement'] = df['placement'].map({'no':0,'yes':1})
# print(df.head(5))
from sklearn .preprocessing import LabelEncoder
le_name = LabelEncoder()
df['Studentname']= le_name.fit_transform(df['Studentname'])
# print(df.head(5))
df_cleaned = df.copy()
# df_cleaned = pd.get_dummies(df_cleaned,columns =['Fscsubject'],drop_first= True)
# df_cleaned= df_cleaned.astype(int)
# # # #  label en
print(df_cleaned['Fscsubject'].unique())
print(df_cleaned['Fscsubject'].value_counts())
df_cleaned['Fscsubject'] = df_cleaned['Fscsubject'].map({
        "computer": 0,
     "Art": 1,
    "Medical": 2,
   "Math":3

})
# print(df_cleaned.head())
x = df_cleaned.drop('placement',axis=1)
y = df_cleaned['placement']
from  sklearn.model_selection import train_test_split
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.20,random_state=42)
# print(x)
# print(y)
# print(x_train.head())
# print(x_test.head())
# print(y_train.head())
# print(y_test.head())
# # # # # # train model
from sklearn .tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
model = DecisionTreeClassifier()
model.fit(x_train,y_train)
y_pred = model.predict(x_test)
# print(y_pred)
accuracy = accuracy_score(y_test,y_pred)
# print(accuracy)
# # # # # # save train model
import joblib
joblib.dump(model,"model.pkl")
joblib.dump(le_name,"name_en"".pkl")


