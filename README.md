
# Smart Disease Prediction System Using Machine Learning

## Project Overview
The Smart Disease Prediction System is an educational machine learning prototype developed using Python, Streamlit, and Random Forest.

It accepts user-selected symptoms and displays an experimental disease prediction, model probability scores, suggested doctor specialization, and general precautions.

**Important:** This project is not medically validated and must not be used for diagnosis or treatment decisions.

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Random Forest Classifier
- Streamlit
- Joblib
- Matplotlib

## Features
- Interactive symptom selection
- Machine learning prediction
- Model probability visualization
- Suggested doctor specialization
- General health precautions
- Input validation

## Project Structure
```text
smart-disease-prediction/
├── models/
│   ├── disease_model.pkl
│   └── symptoms.pkl
├── assets/
├── docs/
├── app.py
├── train_model.py
├── disease_dataset.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

Move into the project folder:

```bash
cd smart-disease-prediction
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the application:

```bash
python -m streamlit run app.py
```

## Model Information
The project uses a Random Forest Classifier.

The current demonstration dataset contains only eight records. Therefore, its predictions and probability scores are not reliable measures of real-world medical performance.

## Future Improvements
- Use a larger, verified, properly licensed dataset.
- Evaluate the model using suitable validation methods.
- Improve prediction reliability.
- Add more symptoms and disease categories.
- Improve the user interface.

## Disclaimer
This application is developed for educational and demonstration purposes only. It does not replace professional medical advice.
## Application Screenshots

### Home Page
![Home Page](assets/screenshots/home-page.png)
