import pandas
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

kidney_data = pandas.read_csv("kidney_disease.csv")

categorical_columns = ["rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"]
kidney_data = kidney_data.drop(columns = categorical_columns)

kidney_data = kidney_data.dropna()

kidney_data["classification"] = kidney_data["classification"].map({"ckd": 1, "notckd": 0})

x = kidney_data.drop(columns=["classification"])
y = kidney_data["classification"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

k_values = [1, 3, 5, 7, 9]

accuracy_test_results = {}
for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(x_train, y_train)
    y_prediction = knn.predict(x_test)

    accuracy = accuracy_score(y_test, y_prediction)
    accuracy_test_results[k] = accuracy

results_dataframe = pandas.DataFrame(list(accuracy_test_results.items()), columns=['k', 'Accuracy'])
print(results_dataframe)

best_k = max(accuracy_test_results, key=accuracy_test_results.get)
print(f"The best value of k is: {best_k} with accuracy: {accuracy_test_results[best_k]:.4f}")


"""
When the k value changes, the sensitivity of the model changes. A smaller k value is more sensitive to noise
and overfitting the data while a larger k value does the opposite, as it is becomes unable to spot trends in
the data, which leads to underfitting.

When k is a very small value, the model would essentially memorize the training data and make its predictions
based on the closest example from the training data.

When the k value is a very large value, the model uses too many data points to average out the results which 

"""