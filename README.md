# DermaScan AI – Skin Cancer Detection System

### Artificial Intelligence Semester Project

## Project Overview

DermaScan AI is an Artificial Intelligence-based web application designed to classify skin lesion images as Benign or Malignant using Machine Learning and Deep Learning techniques.

The system integrates two AI models, Random Forest and CNN MobileNetV2, with a Flask backend and an interactive React frontend.

## Project Objectives

- Classify skin lesion images using Artificial Intelligence.
- Implement Machine Learning and Deep Learning algorithms.
- Perform dataset balancing and image preprocessing.
- Compare the performance of both AI models.
- Develop an interactive and user-friendly web application.

##  Project Team

| Group Member | Role |
|---|---|
| Fatima Gulzar | Project Member |
| Faiza Ashraf | Project Member |

**Supervisor:** Ms. Afrah Naeem

**University:** Bahria University, Islamabad

**Course:** Artificial Intelligence

##  Technologies Used

| Technology | Purpose |
|---|---|
| Python | AI Development |
| TensorFlow | Deep Learning |
| Keras | CNN Model |
| Scikit-learn | Random Forest |
| OpenCV | Image Preprocessing |
| Pandas | Dataset Analysis |
| NumPy | Numerical Operations |
| Matplotlib | Data Visualization |
| Seaborn | Confusion Matrix |
| Flask | Backend Development |
| React.js | Frontend Development |
| Vite | Frontend Environment |
| Axios | API Integration |

##  Dataset Information

The project uses the ISIC 2020 Skin Lesion Dataset obtained from Kaggle.

| Category | Number of Images |
|---|---:|
| Benign | 32,542 |
| Malignant | 584 |
| Total | 33,126 |

Dataset balancing was applied during model development to address class imbalance.

##  AI Models

### Random Forest

Random Forest is a Machine Learning algorithm that combines multiple decision trees to classify skin lesion images.

### CNN MobileNetV2

MobileNetV2 is a Convolutional Neural Network that uses transfer learning to extract image features and classify skin lesions.

##  Model Performance

| Evaluation Metric | Random Forest | CNN MobileNetV2 |
|---|---:|---:|
| Test Accuracy | 93.26% | 95.91% |
| Malignant Precision | 9.56% | 17.53% |
| Malignant Recall | 25.00% | 24.11% |
| F1 Score | 0.1383 | 0.2030 |
| Balanced Accuracy | 59.89% | 60.80% |
| ROC-AUC | 0.8431 | 0.8286 |
| Decision Threshold | 0.76 | 0.92 |

CNN MobileNetV2 achieved a higher overall test accuracy of 95.91%, while Random Forest achieved a higher ROC-AUC score.

However, both models have low malignant-class recall and precision. High overall accuracy alone does not establish reliable cancer detection, particularly because the dataset is highly imbalanced.

##  Key Features

- Interactive and responsive user interface
- Skin lesion image uploading
- Random Forest classification
- CNN MobileNetV2 classification
- AI model selection
- Benign and malignant predictions
- Model score visualization
- Performance comparison
- Experimental result display

##  System Workflow

Image Dataset → Data Preprocessing → Dataset Balancing → Model Training → Model Optimization → Model Evaluation → Flask API → React Interface → Image Classification

##  Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/Fatima-khan95/Skin-Cancer-Detection.git
cd Skin-Cancer-Detection
```

### Step 2: Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Flask Backend

```bash
python app.py
```

Backend URL:

http://127.0.0.1:5000

### Step 5: Run the React Frontend

Open a separate terminal and run:

```bash
cd frontend
npm install
npm run dev
```

Frontend URL:

http://localhost:5173

Keep both the frontend and backend servers running.

The required trained model files must be available for the backend to generate predictions.

##  Future Improvements

- Improve malignant-class recall and precision.
- Apply advanced data augmentation techniques.
- Explore additional Deep Learning models.
- Improve decision threshold selection.
- Introduce explainable AI techniques.
- Validate the models on independent datasets.

##  Conclusion

DermaScan AI demonstrates the application of Machine Learning and Deep Learning in skin lesion classification. The project successfully integrates AI models with a modern web application and provides a comparison of their performance.

Although CNN MobileNetV2 achieved higher overall test accuracy, further improvements are required to make malignant lesion detection more reliable.

##  Disclaimer

This project is developed for educational and research purposes only. It is not a clinically validated diagnostic system and should not replace professional medical advice. Model scores are not verified probabilities of cancer, and a benign prediction does not rule out cancer.

---

Developed as an Artificial Intelligence academic project at Bahria University, Islamabad.
