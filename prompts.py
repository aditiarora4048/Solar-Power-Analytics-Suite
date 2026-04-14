def build_solar_prompt(temperature, humidity, irradiance, wind_speed, panel_efficiency,
                       predicted_power, svm_status, nb_status):
    return f"""
You are an expert solar energy analytics assistant.

The system has produced these machine learning results:

Input Conditions:
- Temperature: {temperature} °C
- Humidity: {humidity} %
- Irradiance: {irradiance}
- Wind Speed: {wind_speed}
- Panel Efficiency: {panel_efficiency} %

ML Outputs:
- Predicted Power Output: {predicted_power}
- SVM Health Status: {svm_status}
- Naive Bayes Health Status: {nb_status}

Your tasks:
1. Explain why the predicted power output may be high, medium, or low.
2. Explain the likely reason for the panel health classification.
3. Give 2-3 maintenance or optimization recommendations.
4. Keep the answer simple, practical, and professional.

Return the answer in clear bullet points.
"""