import pandas as pd
import numpy as np

df=pd.read_csv('c:/Users/dell/OneDrive/Documents/Data science projects/Loan Approval/loan_dataset.csv')
loan=df.copy()

# print(loan.shape)
# print(loan['Applicant_ID'].duplicated().sum())
loan = loan.drop_duplicates(
    subset='Applicant_ID',
    keep='last'
)

num=['Credit_Score','Annual_Income','Co_Applicant_Income','Loan_Amount','Loan_Term_Months','Debt_To_Income_Ratio','LTV_Ratio','Credit_History',	
     'Num_Delinquencies_2yr','Existing_Loans_Count','Years_Employed','Dependents']
loan[num]=loan[num].apply(pd.to_numeric,errors='coerce')

for val in num:
    loan[val]=loan[val].fillna(loan[val].median())
# print(loan[num].head(10))


loan=loan[(loan['Credit_History']>=0)]
laon=loan[(loan['Existing_Loans_Count']>=0)]




loan['Employment_Type']=loan['Employment_Type'].astype(str)
loan['Employment_Type']=loan['Employment_Type'].replace({'salaried':'Salaried', 'SELF-EMPLOYED': 'Self-Employed','nan':np.nan})
loan['Employment_Type']=loan['Employment_Type'].fillna(loan['Employment_Type'].mode()[0])
# print(loan['Employment_Type'].unique())


loan['Education']=loan['Education'].astype(str)
loan['Education']=loan['Education'].replace({'graduate':'Graduate','NOT GRADUATE':'Not Graduate','nan':np.nan})
loan['Education']=loan['Education'].fillna(loan['Education'].mode()[0])
# print(loan['Education'].isnull().sum())


loan['Property_Area']=loan['Property_Area'].astype(str)
loan['Property_Area']=loan['Property_Area'].replace({'RURAL':'Rural','urban':'Urban','Semiurban':'Semi-Urban','nan':np.nan})
loan['Property_Area']=loan['Property_Area'].fillna(loan['Property_Area'].mode()[0])
# print(loan['Property_Area'].isnull().sum())

loan['Loan_Status']=loan['Loan_Status'].astype(str)
loan['Loan_Status']=loan['Loan_Status'].replace({'N':'Rejected','n':'Rejected','No':'Rejected','no':'Rejected','0':'Rejected',
                                                 'Y':'Approved','y':'Approved','Yes':'Approved','yes':'Approved','1':'Approved',
                                                 'nan':np.nan})
loan['Loan_Status']=loan['Loan_Status'].fillna(loan['Loan_Status'].mode()[0])
# print(loan['Loan_Status'].isnull().sum())

# loan.to_csv('c:/Users/dell/OneDrive/Documents/Data science projects/Loan Approval/loan_cleaned_dataset.csv')
# print(loan.isnull().sum())


# MACHINE LEARNING LOGISTIC REGRESSION, DECISION TREE,RANDOM FOREST

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score


# spilting features

X=loan[['Credit_Score','Annual_Income','Co_Applicant_Income','Loan_Amount','Loan_Term_Months','Debt_To_Income_Ratio','LTV_Ratio','Credit_History',	
     'Num_Delinquencies_2yr','Existing_Loans_Count','Years_Employed','Dependents','Employment_Type','Education','Property_Area']]
loan['Loan_Status'] = loan['Loan_Status'].map({
    'Approved': 1,
    'Rejected': 0
})
y=loan['Loan_Status']

X=pd.get_dummies(X,columns=['Employment_Type','Education','Property_Area'],drop_first=True)

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
rel=loan.corr(numeric_only=True)['Loan_Status']
# print(rel.sort_values(ascending=False))

model=LogisticRegression()
model.fit(X_train,y_train)

predictions=model.predict(X_test)
modelacr=accuracy_score(y_test,predictions)

# res=pd.DataFrame({'Actual':y_test,
#                   'Predicted':predictions})

# print(confusion_matrix(y_test,predictions))
# print(accuracy_score(y_test,predictions))
# print(precision_score(y_test,predictions))
# print(recall_score(y_test,predictions))
# print(f1_score(y_test,predictions))

dec=DecisionTreeClassifier(max_depth=3,random_state=42)
dec.fit(X_train,y_train)
prediction=dec.predict(X_test)
decacr=accuracy_score(y_test,prediction)

# print(confusion_matrix(y_test,prediction))
# print(accuracy_score(y_test,prediction))
# print(precision_score(y_test,prediction))
# print(recall_score(y_test,prediction))
# print(f1_score(y_test,prediction))

rn=RandomForestClassifier(n_estimators=100,max_depth=8,random_state=42)
rn.fit(X_train,y_train)
predictionss=rn.predict(X_test)
rnacr=accuracy_score(y_test,predictionss)

# print(rn.score(X_train, y_train))
# print(rn.score(X_test, y_test))
# print(confusion_matrix(y_test,predictionss))
# print(accuracy_score(y_test,predictionss))
# print(precision_score(y_test,predictionss))
# print(recall_score(y_test,predictionss))
# print(f1_score(y_test,predictionss))


import matplotlib.pyplot as plt

# import pandas as pd
# import matplotlib.pyplot as plt
# from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
# import pandas as pd
# import matplotlib.pyplot as plt

# fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# # 1. Loan Status Distribution
# loan['Loan_Status'].value_counts().plot(
#     kind='bar',
#     ax=axes[0]
# )
# axes[0].tick_params(axis='both', labelsize=8)
# axes[0].set_xlabel('Loan Status', fontsize=9)
# axes[0].set_ylabel('Count', fontsize=9)

# # 2. Correlation with Target
# corr = loan.corr(numeric_only=True)['Loan_Status']
# corr = corr.drop('Loan_Status').sort_values()

# corr.plot(
#     kind='barh',
#     ax=axes[1]
# )
# axes[1].set_title('Feature Correlation with Loan Status')
# axes[1].tick_params(axis='both', labelsize=7)

# # 3. Feature Importance
# importance = pd.Series(
#     rn.feature_importances_,
#     index=X_train.columns
# ).sort_values()

# importance.tail(10).plot(
#     kind='barh',
#     ax=axes[2]
# )
# axes[2].tick_params(axis='both', labelsize=7)
# axes[2].set_xlabel('Importance Score', fontsize=9)
# axes[2].set_title('Top 10 Important Features')

# fig.suptitle(
#     'Loan Approval Prediction - Data Analysis Dashboard',
#     fontsize=16
# )

# plt.tight_layout(rect=[0, 0, 1, 0.95])
# plt.show()




from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# 1. Model Comparison

models = [
    'Logistic Regression',
    'Decision Tree',
    'Random Forest'
]

accuracy = [
    modelacr,decacr,rnacr
]

axes[0].bar(models, accuracy)

axes[0].tick_params(axis='both', labelsize=8)
axes[0].set_xlabel('Models', fontsize=9)
axes[0].set_ylabel('Accuracy (%)', fontsize=9)

# 2. Confusion Matrix

cm = confusion_matrix(y_test, predictions)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

disp.plot(
    ax=axes[1],
    colorbar=False
)

axes[1].tick_params(axis='both', labelsize=8)

fig.suptitle(
    'Loan Approval Prediction - Model Evaluation Dashboard',
    fontsize=16
)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()

