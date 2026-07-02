import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
# Load the dataset
df = pd.read_csv("train.csv")

print("First 5 Rows of the Titanic Dataset:")
print(df.head())
print("\nDataset Shape:")
print(df.shape)
rows, columns = df.shape

print("Number of Rows:", rows)
print("Number of Columns:", columns)
print("\nMissing Values in Each Column:")
print(df.isnull().sum())
# Fill missing Age values with the mean
df["Age"] = df["Age"].fillna(df["Age"].mean())
# Fill missing Embarked values with the mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
# Remove Cabin column
df = df.drop(columns=["Cabin"])
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())
print("\nNumber of Duplicate Records:")
print(df.duplicated().sum())
df = df.drop_duplicates()
print("\nDuplicate Records After Removing:")
print(df.duplicated().sum())
# Create a new feature called FamilySize
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

print("\nFirst 5 Rows with FamilySize:")
print(df[["SibSp", "Parch", "FamilySize"]].head())
scaler = StandardScaler()

df[["Age", "Fare", "FamilySize"]] = scaler.fit_transform(
    df[["Age", "Fare", "FamilySize"]]
)

print("\nStandardized Columns:")
print(df[["Age", "Fare", "FamilySize"]].head())
X = df.drop(columns=["PassengerId", "Name", "Ticket", "Survived"])

y = df["Survived"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)