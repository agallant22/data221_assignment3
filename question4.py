import pandas
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

kidney_data = pandas.read_csv("kidney_disease.csv")

categorical_columns = ["rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"]
kidney_data = kidney_data.drop(columns = categorical_columns)

kidney_data = kidney_data.dropna()

kidney_data["classification"] = kidney_data["classification"].map({"ckd": 1, "notckd": 0})

x = kidney_data.drop(columns = ["classification"])
y = kidney_data["classification"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

# print(x_train)
# print(y_train)
# print(x_test)
# print(y_test)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(x_train, y_train)

y_prediction = knn.predict(x_test)

confusion_matrix = confusion_matrix(y_test, y_prediction)
print("Confusion Matrix")
print(confusion_matrix)

accuracy = accuracy_score(y_test, y_prediction)
precision = precision_score(y_test, y_prediction)
recall = recall_score(y_test, y_prediction)
f1 = f1_score(y_test, y_prediction)

print(f"Accuracy: {accuracy}")
print(f"Precision: {precision}")
print(f"Recall: {recall}")
print(f"F1: {f1}")

"""
True Positive would be when a patient has kidney disease and is predicted to have kidney disease.
True Negative would be when a patient does not have kidney disease and is predicted to not have kidney disease.
False Positive would be when a patient does not have kidney disease but they are predicted to have kidney disease.
False Negative would be when a patient has kidney disease but they are predicted to not have kidney disease.

Accuracy may not be enough because it can be a bit misleading depending on the dataset.
A model can have high accuracy if for example a dataset was skewed one way or the other and its predictions were always aligned with this.
For example, if 95% of people did not have kidney disease and the model predicted nobody had it, technically it would be 95%
accurate, but it would be missing the 5% of people that do have kidney disease.

The most important metric in this situation would be recall. This is because it is measuring for positive cases.
Because missing a kidney disease diagnosis would be considered very serious, we want to avoid false negatives at all cost,
as it could lead to serious health complications, so having high recall will reduce the chance that an actual diagnosis
is missed.
"""