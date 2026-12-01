#impport 
import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

#load the dataset
iris = load_iris()

X = iris.data
y = iris.target

print("Features:", X.shape)
print("Target:", y.shape)

#split the dataset 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

#feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

#build the MLP model
def create_model(learning_rate):

    model = keras.Sequential([
        keras.layers.Input(shape=(4,)),
        keras.layers.Dense(10, activation='relu'),
        keras.layers.Dense(8, activation='relu'),
        keras.layers.Dense(3, activation='softmax')
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

#experiment with different learning rates and epochs
learning_rates = [0.1, 0.01, 0.001]
epochs_list = [10, 50, 100]

results = {}

for lr in learning_rates:

    for epochs in epochs_list:

        print("\nLearning Rate:", lr, "Epochs:", epochs)

        model = create_model(lr)

        history = model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=8,
            validation_split=0.2,
            verbose=0
        )

        loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

        results[(lr, epochs)] = accuracy

        print("Test Loss:", loss)
        print("Test Accuracy:", accuracy)

#display results and plot performance
print("\nPerformance Comparison")

for (lr, epochs), accuracy in results.items():

    print(
        "Learning Rate:", lr,
        "| Epochs:", epochs,
        "| Accuracy:", round(accuracy * 100, 2), "%"
    )

#visulize the results
for lr in learning_rates:

    accuracies = [
        results[(lr, epochs)] * 100
        for epochs in epochs_list
    ]

    plt.plot(
        epochs_list,
        accuracies,
        marker='o',
        label=f'Learning Rate = {lr}'
    )

plt.xlabel("Number of Epochs")
plt.ylabel("Test Accuracy (%)")
plt.title("Effect of Learning Rate and Epochs")
plt.legend()
plt.grid()
plt.show()

#evaluate the best model
best_lr, best_epochs = max(results, key=results.get)

print("Best Learning Rate:", best_lr)
print("Best Epochs:", best_epochs)

best_model = create_model(best_lr)

best_model.fit(
    X_train,
    y_train,
    epochs=best_epochs,
    batch_size=8,
    verbose=0
)

y_pred = np.argmax(best_model.predict(X_test), axis=1)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))