# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
# from sklearn.preprocessing import LabelEncoder
# from sklearn import tree
# import matplotlib.pyplot as plt

# # 1. Load the data (Using local filename)
# # Note: Ensure 'train.csv' is in your D:\comedkeras folder
# try:
#     df = pd.read_csv("decision_tress.csv")
# except FileNotFoundError:
#     print("Error: train.csv not found. Make sure you are in the correct folder.")
#     exit()

# # 2. CLEANING DATA (This fixes your '3+' error)
# # Replace '3+' with '3' and fill missing values with 0
# df['Dependents'] = df['Dependents'].astype(str).str.replace('+', '', regex=False)
# df['Dependents'] = pd.to_numeric(df['Dependents'], errors='coerce').fillna(0).astype(int)

# # 3. FILL MISSING VALUES (To avoid NaN errors)
# for col in df.columns:
#     if df[col].dtype == 'object':
#         df[col] = df[col].fillna(df[col].mode()[0]) # Text: use most frequent
#     else:
#         df[col] = df[col].fillna(df[col].mean())    # Numbers: use average

# # 4. ENCODE TEXT TO NUMBERS
# le = LabelEncoder()
# cat_cols = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area', 'Loan_Status']
# for col in cat_cols:
#     df[col] = le.fit_transform(df[col])

# # --- PART 1: CLASSIFICATION (Predicting Loan_Status) ---
# X_clf = df.drop(['Loan_ID', 'Loan_Status'], axis=1)
# y_clf = df['Loan_Status']

# X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_clf, y_clf, test_size=0.2, random_state=42)

# clf = DecisionTreeClassifier(max_depth=6)
# clf.fit(X_train_c, y_train_c)
# print(f"Classification Accuracy: {clf.score(X_test_c, y_test_c):.2%}")

# # --- PART 2: REGRESSION (Predicting LoanAmount) ---
# X_reg = df.drop(['Loan_ID', 'LoanAmount', 'Loan_Status'], axis=1)
# y_reg = df['LoanAmount']

# X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

# reg = DecisionTreeRegressor(max_depth=6)
# reg.fit(X_train_r, y_train_r)
# print(f"Regression Result (First Prediction): {reg.predict(X_test_r[:1])[0]:.2f}")

# tree.plot_tree(clf)
# plt.show()

# importances = pd.Series(clf.feature_importances_, index=X_clf.columns)
# print("\n--- Feature Importance ---")
# print(importances.sort_values(ascending=False))

# plt.figure(figsize=(20,10))

# # Plot the tree
# tree.plot_tree(clf, 
#                feature_names=X_clf.columns,  
#                class_names=['Rejected', 'Approved'],
#                filled=True, 
#                rounded=True, 
#                fontsize=12)

# # Save the image
# plt.savefig('loan_decision_tree.png')
# print("\nTree visualization saved as 'loan_decision_tree.png' in your folder.")



import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# 1. Load and Clean (Same logic as before)
df = pd.read_csv("decision_tress.csv")
df['Dependents'] = df['Dependents'].astype(str).str.replace('+', '', regex=False)
df['Dependents'] = pd.to_numeric(df['Dependents'], errors='coerce').fillna(0).astype(int)

for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].fillna(df[col].mode()[0])
    else:
        df[col] = df[col].fillna(df[col].mean())

le = LabelEncoder()
cat_cols = ['Gender', 'Married', 'Education', 'Self_Employed', 'Property_Area', 'Loan_Status']
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

# --- PART 1: RANDOM FOREST CLASSIFICATION ---
X_clf = df.drop(['Loan_ID', 'Loan_Status'], axis=1)
y_clf = df['Loan_Status']
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X_clf, y_clf, test_size=0.2, random_state=42)

# n_estimators=100 means we are building 100 separate trees
rf_clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
rf_clf.fit(X_train_c, y_train_c)

print(f"Random Forest Accuracy: {rf_clf.score(X_test_c, y_test_c):.2%}")

# --- PART 2: RANDOM FOREST REGRESSION ---
X_reg = df.drop(['Loan_ID', 'LoanAmount', 'Loan_Status'], axis=1)
y_reg = df['LoanAmount']
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

rf_reg = RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42)
rf_reg.fit(X_train_r, y_train_r)

print(f"RF Regression Result (First Prediction): {rf_reg.predict(X_test_r[:1])[0]:.2f}")

# Feature Importance comparison
importances = pd.Series(rf_clf.feature_importances_, index=X_clf.columns)
print("\n--- RF Feature Importance ---")
print(importances.sort_values(ascending=False))