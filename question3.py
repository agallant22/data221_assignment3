import pandas
from sklearn.model_selection import train_test_split

kidney_data = pandas.read_csv("kidney_disease.csv")

x = kidney_data.drop(columns=["classification"])
y = kidney_data["classification"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

print(f"Training data shape: {x_train.shape}")
print(f"Test data shape: {x_test.shape}")

"""
If you train and test a model using the same data, the model can memorize the data and it will end up
performing really well on this data specifically but when new, untrained data is introduced, the model may
not perform well on this.

The testing set is used to test the model to see how accurate it is and how well it performs so we
understand it's reliability before using it on new data.
"""