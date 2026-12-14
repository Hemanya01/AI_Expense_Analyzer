
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "expense_category_model.joblib"

MODEL_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# TRAINING DATA
# --------------------------------------------------

training_data = {
    "Food": [
        "chicken biryani",
        "vegetable fried rice",
        "pizza and burger",
        "grocery vegetables",
        "restaurant dinner",
        "breakfast dosa",
        "milk bread eggs",
        "coffee and snacks",
        "lunch at restaurant",
        "fruits and groceries",
        "ice cream",
        "food delivery",
    ],

    "Transport": [
        "uber ride",
        "ola cab",
        "bus ticket",
        "train fare",
        "petrol for bike",
        "car fuel",
        "auto rickshaw",
        "metro ticket",
        "vehicle parking",
        "bike taxi",
        "cab booking",
        "diesel refill",
    ],

    "Shopping": [
        "amazon headphones",
        "new clothes",
        "shopping at mall",
        "mobile phone purchase",
        "shoes purchase",
        "online shopping",
        "new laptop bag",
        "watch purchase",
        "fashion accessories",
        "electronics purchase",
        "shirt and jeans",
        "household items",
    ],

    "Entertainment": [
        "movie ticket",
        "netflix subscription",
        "concert ticket",
        "video game purchase",
        "amusement park",
        "music subscription",
        "cinema snacks",
        "gaming recharge",
        "weekend entertainment",
        "theatre booking",
        "ott subscription",
        "sports event ticket",
    ],

    "Healthcare": [
        "doctor consultation",
        "hospital bill",
        "medical checkup",
        "medicine purchase",
        "pharmacy bill",
        "blood test",
        "dental treatment",
        "eye checkup",
        "health insurance payment",
        "medical expenses",
        "clinic visit",
        "prescription medicines",
    ],

    "Education": [
        "college fees",
        "school tuition fees",
        "online course",
        "programming course",
        "textbook purchase",
        "exam fees",
        "college books",
        "coding classes",
        "certification course",
        "educational materials",
        "workshop registration",
        "training program",
    ],

    "Bills": [
        "electricity bill",
        "water bill",
        "internet bill",
        "mobile recharge",
        "telephone bill",
        "gas bill",
        "wifi payment",
        "postpaid bill",
        "monthly utility bill",
        "broadband payment",
        "phone bill",
        "utility charges",
    ],

    "Rent": [
        "house rent",
        "monthly room rent",
        "apartment rent",
        "hostel rent",
        "flat rental payment",
        "office rent",
        "room lease payment",
        "monthly accommodation rent",
        "house rental",
        "pg accommodation rent",
        "building rent",
        "rental payment",
    ],

    "Travel": [
        "flight ticket",
        "hotel booking",
        "holiday trip",
        "tour package",
        "vacation expenses",
        "travel accommodation",
        "resort booking",
        "international trip",
        "travel agency payment",
        "sightseeing expenses",
        "trip booking",
        "travel luggage",
    ],

    "Other": [
        "charity donation",
        "birthday gift",
        "personal expenses",
        "unexpected expense",
        "miscellaneous payment",
        "gift for friend",
        "house repair",
        "pet expenses",
        "other payment",
        "personal service",
        "general expense",
        "unclassified purchase",
    ],
}


# --------------------------------------------------
# PREPARE TRAINING DATA
# --------------------------------------------------

descriptions = []
categories = []

for category, examples in training_data.items():
    for example in examples:
        descriptions.append(example)
        categories.append(category)


# --------------------------------------------------
# TRAIN MACHINE LEARNING MODEL
# --------------------------------------------------

def train_model():

    model = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                ngram_range=(1, 2),
                strip_accents="unicode"
            )
        ),
        (
            "classifier",
            LogisticRegression(max_iter=1000)
        )
    ])

    model.fit(descriptions, categories)

    joblib.dump(model, MODEL_PATH)

    return model


# --------------------------------------------------
# LOAD OR TRAIN MODEL
# --------------------------------------------------

def load_model():

    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)

    return train_model()


model = load_model()


# --------------------------------------------------
# PREDICT EXPENSE CATEGORY
# --------------------------------------------------

def predict_category(description):

    if not isinstance(description, str) or not description.strip():
        raise ValueError("Please enter an expense description.")

    prediction = model.predict([description])[0]

    probabilities = model.predict_proba([description])[0]
    confidence = max(probabilities) * 100

    return {
        "category": prediction,
        "confidence": round(confidence, 2)
    }


# --------------------------------------------------
# TEST MODEL MANUALLY
# --------------------------------------------------

if __name__ == "__main__":

    test_expenses = [
        "Chicken biryani",
        "Uber ride to college",
        "Bought new shoes",
        "Electricity bill payment",
        "Movie ticket",
        "Doctor appointment"
    ]

    print("\nAI EXPENSE CATEGORY PREDICTIONS")
    print("--------------------------------")

    for expense in test_expenses:

        result = predict_category(expense)

        print(
            f"{expense:<30} "
            f"-> {result['category']:<15} "
            f"Confidence: {result['confidence']}%"
        )
