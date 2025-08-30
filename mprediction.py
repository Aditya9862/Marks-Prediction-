import pandas as pd;
import numpy as np
import matplotlib.pyplot as plt
import pickle
# matplotlib => python library for creating vaizuliations like charts,plots, graphs
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression 
from sklearn.metrics import mean_absolute_error, r2_score

data = pd.read_csv('student_scores.csv')

print("first 5 rows of the dataset")
print(data.head())

x = data[["Hours"]]
y = data["Scores"]

x_train, x_test, y_train, y_test = train_test_split(x, y, train_size=0.2, random_state=42)

model = LinearRegression()
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

print("\nModel Performannce:")
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))
print("R2 Score:",r2_score(y_test, y_pred))

plt.scatter(x,y, color="blue", label="Actual Data")
plt.plot(x, model.predict(x), color="red", linewidth=2, label="Regression Line")
plt.xlabel("HoursStudied")
plt.ylabel("Marks Scored")
plt.title("marks prediction using Linear Regression")
plt.legend()
plt.show()


with open("marks_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\n✅ Model saved as marks_model.pkl")

# --- Load model from Pickle and test ---
with open("marks_model.pkl", "rb") as file:
    loaded_model = pickle.load(file)


hours = [[7.69]]
predicted_marks = model.predict(hours)
print(f"\n Predicted Marks for studying {hours[0][0]} hrs = {predicted_marks[0]:.2f}")