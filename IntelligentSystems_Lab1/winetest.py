# %%
import pandas as pd

# %%
data = pd.read_csv("C:/Users/Asus Vivobook/Downloads/IntelligentSystems_Lab1/winequality-red(fixed).csv")
print(data.head())

# %%
x = data.drop('quality',axis=1)
y = data['quality']

# %%
from sklearn.model_selection import train_test_split

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42)


# %%
from sklearn.tree import DecisionTreeClassifier

model = DecisionTreeClassifier(random_state=42)
model.fit(x_train, y_train)


# %%
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

y_pred = model.predict(x_test)

print(f"Accuracy: {accuracy_score(y_test, y_pred):.2f}")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("Classification Report:")
print(classification_report(y_test, y_pred))



