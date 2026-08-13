import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. Load the dataset
data = pd.read_csv("iris_dataset.csv")

print("First 5 rows of the dataset:")
print(data.head())

# 2. Separate features and target
X = data[["sepal_length", "sepal_width", "petal_length", "petal_width"]]
y = data["species"]

# 3. Split the dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Create the classifier
model = LogisticRegression(max_iter=200)

# 5. Train the classifier
model.fit(X_train, y_train)

# 6. Make predictions
y_pred = model.predict(X_test)

# 7. Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(f"{accuracy * 100:.2f}%")

# 8. Classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# 9. Test with a new flower
new_flower = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(new_flower)

print("Prediction for new flower:")
print(prediction[0])