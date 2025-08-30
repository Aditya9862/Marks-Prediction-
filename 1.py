import pickle

with open("marks_model.pkl", "rb") as file:
    loaded_model = pickle.load(file)

# Example input (hours studied)
hours = [[6.2]]
predicted_marks = loaded_model.predict(hours)

print(f"Predicted Marks for studying {hours[0][0]} hrs = {predicted_marks[0]:.2f}")