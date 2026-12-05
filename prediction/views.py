
import joblib
import pandas as pd

from pathlib import Path
from django.conf import settings
from django.shortcuts import render


# Load trained Random Forest model
MODEL_PATH = "config/rfc .pkl"

model = joblib.load(MODEL_PATH)

# Feature order used during training
features = [
    'Person ID',
    'Gender',
    'Age',
    'Occupation',
    'Sleep Duration',
    'Quality of Sleep',
    'Physical Activity Level',
    'Stress Level',
    'BMI Category',
    'Heart Rate',
    'Daily Steps',
    'Systolic',
    'Diastolic'
]


# Category mappings
gender_mapping = {
    'Female': 0,
    'Male': 1
}

occupation_mapping = {
    'Accountant': 0,
    'Doctor': 1,
    'Engineer': 2,
    'Lawyer': 3,
    'Nurse': 4,
    'Sales Representative': 5,
    'Salesperson': 6,
    'Scientist': 7,
    'Software Engineer': 8,
    'Teacher': 9
}

bmi_mapping = {
    'Normal': 0,
    'Normal Weight': 1,
    'Obese': 2,
    'Overweight': 3
}


def home(request):
    return render(request, 'prediction/home.html')


def predict(request):

    context = {
        'genders': gender_mapping.keys(),
        'occupations': occupation_mapping.keys(),
        'bmi_categories': bmi_mapping.keys()
    }

    if request.method == 'POST':

        try:
            person_id = int(request.POST['person_id'])
            gender = request.POST['gender']
            age = int(request.POST['age'])
            occupation = request.POST['occupation']
            sleep_duration = float(request.POST['sleep_duration'])
            quality_of_sleep = int(request.POST['quality_of_sleep'])
            physical_activity = int(
                request.POST['physical_activity_level']
            )
            stress_level = int(request.POST['stress_level'])
            bmi = request.POST['bmi_category']
            heart_rate = int(request.POST['heart_rate'])
            daily_steps = int(request.POST['daily_steps'])
            systolic = int(request.POST['systolic'])
            diastolic = int(request.POST['diastolic'])

            # Encode categorical values
            gender = gender_mapping[gender]
            occupation = occupation_mapping[occupation]
            bmi = bmi_mapping[bmi]

            # Create input DataFrame
            input_data = pd.DataFrame([[
                person_id,
                gender,
                age,
                occupation,
                sleep_duration,
                quality_of_sleep,
                physical_activity,
                stress_level,
                bmi,
                heart_rate,
                daily_steps,
                systolic,
                diastolic
            ]], columns=features)

            # Predict
            result = model.predict(input_data)[0]

            # Temporary class mapping:
            # VERIFY this against your training notebook!
            result_mapping = {
                0: 'Insomnia',
                1: 'Sleep Apnea',
                2: 'No Disorder'
            }

            prediction_result = result_mapping.get(
                int(result), 'Unknown'
            )

            context['prediction_result'] = prediction_result

        except (ValueError, KeyError) as e:
            context['error'] = f'Invalid input: {e}'

        except Exception as e:
            context['error'] = f'Prediction error: {e}'

    return render(request, 'prediction/form.html', context)
