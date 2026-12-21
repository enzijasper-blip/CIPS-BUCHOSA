Curriculum Implementation Prediction Model

Overview

The Curriculum Implementation Prediction System (CIPS) is an experimental Data Science and Machine Learning project designed to explore the prediction of implementation levels of Tanzania's 2023 Ordinary Secondary Education Curriculum.

The project applies machine learning techniques to examine factors that may influence curriculum implementation.

Live Dashboard

Access the live application here:

"Open CIPS Dashboard" (https://enzijasper-blip-cips-buchosa-dashboard-bwst1p.streamlit.app/)

Project Objectives

- Explore factors associated with curriculum implementation.
- Develop a machine learning model for predicting implementation levels.
- Present predictions and data insights through an interactive dashboard.
- Demonstrate how Data Science can support education planning and decision-making.

Key Factors

The project explores the following factors:

1. Teacher preparedness.
2. Teaching and learning materials.
3. School infrastructure.
4. School management.
5. Educational supervision.

Dashboard Features

- Project overview.
- School-level prediction.
- Dataset explorer.
- Data summaries and visualizations.
- Machine learning prediction interface.

Machine Learning

The project uses Python and Scikit-learn. A Random Forest classification model is deployed in the current prototype.

Important Data Notice

The current dataset is synthetic (hypothetical) data created for demonstration and development purposes.

The dashboard's current predictions and statistics must not be interpreted as actual school performance, official findings, or validated evidence.

The synthetic dataset can be replaced with properly collected, authorized, and quality-checked real-world data in a future version. The model will then need to be retrained and evaluated using the new data.

Technology Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Matplotlib
- Seaborn

Run Locally

Clone the repository:

git clone https://github.com/enzijasper-blip/CIPS-BUCHOSA.git

Install dependencies:

pip install -r requirements.txt

Run the application:

streamlit run dashboard.py

Project Status

Experimental Prototype — Version 1.0

Developed as an educational Data Science and Machine Learning project.
