# Customer Churn Prediction

A machine learning project to predict customer churn using Random Forest Classification.

## 📁 Project Structure

```
Customer-Churn-Prediction/
│
├── churn_dataset_2000.csv          # Dataset with 2000 customer records
├── churn_prediction.py             # Main Python script
├── README.md                       # Project documentation
└── screenshots/                    # Folder for project screenshots
```

## 🔧 Requirements

- Python 3.8+
- pandas
- scikit-learn
- matplotlib
- seaborn

## 📦 Installation

1. **Clone or download the project**

2. **Install required libraries:**
   ```bash
   pip install pandas scikit-learn matplotlib seaborn
   ```

## 🚀 Usage

Run the prediction script:

```bash
python churn_prediction.py
```

## 📊 Project Steps

### Step 1: Data Loading
- Load the CSV dataset into a pandas DataFrame
- Display the first few rows and dataset info

### Step 2: Data Preprocessing
- Convert categorical columns to numerical values using LabelEncoder
- Prepare data for machine learning

### Step 3: Data Splitting
- Split dataset into training (80%) and testing (20%) sets
- Random state set to 42 for reproducibility

### Step 4: Model Training
- Train a Random Forest Classifier on the training data
- Uses default hyperparameters

### Step 5: Model Evaluation
- Make predictions on the test set
- Calculate accuracy score to evaluate model performance

### Step 6: Feature Importance
- Extract feature importances from the trained model
- Visualize feature importance using a horizontal bar chart

## 📈 Expected Output

The script will output:
- First rows of the dataset
- Dataset information and shape
- Data after encoding
- Training and test set sizes
- Model accuracy score
- A visualization of feature importance

## 🤖 Model Details

- **Algorithm**: Random Forest Classifier
- **Features**: All columns except "Churn" target variable
- **Target Variable**: "Churn" (customer churn indicator)
- **Train/Test Split**: 80/20

## 💡 Future Improvements

- Hyperparameter tuning
- Cross-validation
- Feature scaling
- Other algorithms (Gradient Boosting, SVM, etc.)
- Confusion matrix and classification report
- ROC-AUC curves
- Feature engineering

## 📝 Notes

- Ensure `churn_dataset_2000.csv` is in the same directory as `churn_prediction.py`
- The script handles categorical variables automatically
- Feature importance helps identify key drivers of customer churn
