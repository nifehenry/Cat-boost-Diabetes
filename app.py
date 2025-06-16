import gradio as gr
import joblib
import numpy as np

# Load the trained model
model = joblib.load("C:\\Users\\USER\\Desktop\\DiabetesCatboost\\model\\catboost_model.joblib")

# Encodings
race_encoding = {'AfricanAmerican': 0, 'Asian': 1, 'Caucasian': 2, 'Hispanic': 3, 'Other': 4}
age_encoding = {'[0-40]': 0, '[40-50]': 1, '[50-60]': 2, '[60-70]': 3, '[70-80]': 4, '[80-100]': 5}
admission_type_encoding = {'Elective': 0, 'Emergency': 1, 'Newborn': 2, 'Other': 3}
admission_source_encoding = {'Emergency Room': 0, 'Other': 1, 'Physician Referral': 2}
change_encoding = {'No': 0, 'Yes': 1}
diabetes_med_encoding = {'No': 0, 'Yes': 1}
primary_diag_encoding = {
    'Circulatory': 0, 'Diabetes': 1, 'Digestive': 2, 'Genitourinary': 3,
    'Injury': 4, 'Musculoskeletal': 5, 'Neoplasms': 6, 'Other': 7, 'Respiratory': 8
}

# Prediction function
def predict_readmission(race, age, admission_type, admission_source, time_in_hospital,
                        num_lab_procedures, num_medications, change, diabetesMed,
                        primary_diagnosis):
    
    # Encode inputs
    race_val = race_encoding[race]
    age_val = age_encoding[age]
    adm_type_val = admission_type_encoding[admission_type]
    adm_source_val = admission_source_encoding[admission_source]
    change_val = change_encoding[change]
    diabetes_val = diabetes_med_encoding[diabetesMed]
    primary_diag_val = primary_diag_encoding[primary_diagnosis]
    
    # Build feature vector
    features = [race_val, age_val, adm_type_val, adm_source_val,
                time_in_hospital, num_lab_procedures, num_medications,
                change_val, diabetes_val, primary_diag_val]
    
    # Reshape for prediction
    input_array = np.array(features).reshape(1, -1)
    
    # Predict
    prediction = model.predict(input_array)[0]
    
    # Return human-readable result
    return "Patient wil be readmitted (<30 days)" if prediction == 1 else "Patient will not be readmitted"

# Gradio Blocks UI
with gr.Blocks() as demo:
    gr.Image(value="C:\\Users\\USER\\Desktop\\DiabetesCatboost\\hospital_diabetes.jpg.jpg", show_label=False)
    gr.Markdown("## Hospital Readmission Prediction")
    gr.Markdown("Predict whether a patient will be readmitted within 30 days based on selected features.")

    with gr.Row():
        race = gr.Dropdown(list(race_encoding.keys()), label="Race")
        age = gr.Dropdown(list(age_encoding.keys()), label="Age")

    with gr.Row():
        admission_type = gr.Dropdown(list(admission_type_encoding.keys()), label="Admission Type")
        admission_source = gr.Dropdown(list(admission_source_encoding.keys()), label="Admission Source")

    with gr.Row():
        time_in_hospital = gr.Slider(1, 20, step=1, label="Time in Hospital (days)")
        num_lab_procedures = gr.Slider(1, 150, step=1, label="Number of Lab Procedures")

    with gr.Row():
        num_medications = gr.Slider(1, 100, step=1, label="Number of Medications")
        change = gr.Radio(["No", "Yes"], label="Change of Medications")

    with gr.Row():
        diabetesMed = gr.Radio(["No", "Yes"], label="Diabetes Medications")
        primary_diagnosis = gr.Dropdown(list(primary_diag_encoding.keys()), label="Primary Diagnosis")

    predict_button = gr.Button("Predict")
    output = gr.Textbox(label="Prediction Result")

    predict_button.click(
        predict_readmission,
        inputs=[race, age, admission_type, admission_source,
                time_in_hospital, num_lab_procedures, num_medications,
                change, diabetesMed, primary_diagnosis],
        outputs=output
    )

demo.launch()
