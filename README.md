# 💰 AI Expense Analyzer

An intelligent expense management and analysis application that helps users track their daily expenses, automatically categorize spending, predict future expenses, and receive personalized saving recommendations.

The application combines Python, Machine Learning, Streamlit, and PostgreSQL to provide an interactive expense analysis dashboard.

## 🚀 Features

- **Expense Management:** Add, view, update, delete, and manage daily expenses.
- **AI-Based Expense Categorization:** Automatically predicts expense categories from descriptions using Machine Learning.
- **Expense Prediction:** Predicts upcoming monthly expenses using historical spending data and Linear Regression.
- **Spending Analytics:** Visualizes expenses through interactive charts and category-wise analysis.
- **Saving Recommendations:** Provides suggestions to help users identify spending patterns and potential savings.
- **PostgreSQL Database:** Stores expense records in a relational database.
- **Interactive Dashboard:** Provides a user-friendly interface built with Streamlit.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Frontend and web application |
| PostgreSQL | Database management |
| Pandas | Data processing and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| TF-IDF | Text feature extraction |
| Logistic Regression | Expense categorization |
| Linear Regression | Monthly expense prediction |
| Plotly | Interactive visualizations |
| Joblib | Saving and loading trained models |
| Psycopg2 | PostgreSQL connectivity |

## 🧠 Machine Learning Modules

### 1. Expense Categorization

Uses TF-IDF vectorization and Logistic Regression to analyze expense descriptions and predict the appropriate category.

### 2. Expense Prediction

Uses historical monthly expense data and Linear Regression to estimate future spending. When there is insufficient history, the application uses a historical-average baseline.

### 3. Saving Recommendations

Analyzes spending patterns and generates rule-based recommendations to help users control unnecessary expenses and save money.

## 📂 Project Structure

```text
AI_Expense_Analyzer/
│
├── app.py
├── database.py
├── expense_manager.py
├── categorization.py
├── prediction.py
├── recommendations.py
├── analysis.py
│
├── models/
│   ├── expense_category_model.joblib
│   └── expense_prediction_model.joblib
│
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
│
├── tests/
└── data/
```

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/Hemanya01/AI_Expense_Analyzer.git
```

### Step 2: Open the Project Folder

```bash
cd AI_Expense_Analyzer
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Configure PostgreSQL

Install PostgreSQL and create a database named:

```text
ai_expense_analyzer
```

Create a `.env` file in the project root directory and configure your database credentials:

```env
DB_HOST=localhost
DB_PORT=5433
DB_NAME=ai_expense_analyzer
DB_USER=postgres
DB_PASSWORD=your_password
```

Replace `your_password` with your own PostgreSQL password.

Do not upload the `.env` file to GitHub.

### Step 7: Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

## 📊 Application Modules

| Module | Description |
|---|---|
| Dashboard | Displays overall expense information |
| Add Expense | Allows users to record expenses |
| View Expenses | Displays saved expense records |
| Manage Expenses | Updates and deletes expense records |
| Analytics | Provides graphical expense analysis |
| Predictions | Estimates future monthly expenses |
| Saving Recommendations | Provides spending improvement suggestions |

## 🗄️ Database

The application uses PostgreSQL to store expense information.

The expense table includes:

- Expense ID
- Amount
- Category
- Description
- Date
- Payment Method
- Created Timestamp

## 🌐 Deployment

The application is designed for deployment using **Streamlit Community Cloud**.

A hosted PostgreSQL database is required for the cloud deployment because the local PostgreSQL database on your computer cannot be accessed directly by the deployed application.

Deployment configuration and database credentials should be maintained securely using the hosting platform's secrets management.

## 🔮 Future Enhancements

- User registration and login.
- Separate expense records for multiple users.
- Budget planning and alerts.
- Advanced spending predictions.
- Monthly financial reports.
- Export expense reports to PDF and Excel.
- Mobile-friendly interface.

## 👩‍💻 Developed By

**AI Expense Analyzer Project**

GitHub Repository:  
https://github.com/Hemanya01/AI_Expense_Analyzer

---

*An intelligent approach to tracking expenses, understanding spending habits, and making better financial decisions.*