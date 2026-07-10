
import numpy as np
import pickle
model = pickle.load(open("diabetes_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
pregnancies = int(input("Enter Pregnancies: "))
glucose = int(input("Enter Glucose: "))
blood_pressure = int(input("Enter Blood Pressure: "))
skin_thickness = int(input("Enter Skin Thickness: "))
insulin = int(input("Enter Insulin: "))
bmi = float(input("Enter BMI: "))
diabetes_pedigree = float(input("Enter Diabetes Pedigree Function: "))
age = int(input("Enter Age: "))

patient = np.array([[
    pregnancies,
    glucose,
    blood_pressure,
    skin_thickness,
    insulin,
    bmi,
    diabetes_pedigree,
    age
]])
patient = scaler.transform(patient)
prediction = model.predict(patient)
probability = model.predict_proba(patient)
if prediction[0] == 1:
    print("The person is likely Diabetic.")
else:
    print("The person is likely Not Diabetic.")

print(f"Prediction Probability: {probability[0][1] *100:.2f}%")