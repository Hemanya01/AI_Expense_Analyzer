
import os
import re
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "expense_category_model.joblib")

MODEL_VERSION = "2.0"

os.makedirs(MODEL_DIR, exist_ok=True)


# ==========================================================
# 2. TRAINING DATA
# ==========================================================

training_data = {

    "Food": [
        "chicken biryani",
        "vegetable biryani",
        "ordered pizza",
        "burger and fries",
        "restaurant dinner",
        "lunch at restaurant",
        "breakfast at hotel",
        "bought groceries",
        "vegetables and fruits",
        "milk and bread",
        "grocery shopping for kitchen",
        "food delivery order",
        "swiggy food order",
        "zomato food order",
        "coffee and snacks",
        "tea and biscuits",
        "dinner with friends",
        "lunch with family",
        "restaurant food",
        "pub food",
        "ice cream",
        "chocolate and sweets",
        "bought cooking ingredients",
        "ordered dosa and idli",
        "food expenses",
        "canteen lunch",
        "street food",
        "bakery items",
        "purchased vegetables",
        "monthly grocery bill"
    ],

    "Transport": [
        "uber ride to college",
        "ola cab fare",
        "auto rickshaw fare",
        "bus ticket",
        "metro ticket",
        "petrol for bike",
        "diesel for car",
        "fuel expenses",
        "car parking fee",
        "bike taxi ride",
        "cab ride to office",
        "daily bus pass",
        "train ticket for local travel",
        "vehicle servicing",
        "car repair charges",
        "bike puncture repair",
        "toll gate payment",
        "airport cab fare",
        "transportation charges",
        "college bus fee",
        "local auto fare",
        "bike fuel expenses",
        "car fuel refill",
        "bus fare to college",
        "taxi fare",
        "vehicle maintenance"
    ],

    "Shopping": [
        "bought new shoes",
        "purchased new clothes",
        "bought a new shirt",
        "purchased jeans",
        "bought a handbag",
        "purchased a watch",
        "bought a mobile phone",
        "purchased headphones",
        "bought a laptop bag",
        "online shopping order",
        "amazon shopping",
        "flipkart shopping",
        "bought cosmetics",
        "purchased skincare products",
        "bought sunglasses",
        "purchased a backpack",
        "bought household items",
        "purchased kitchen appliances",
        "bought a new dress",
        "shopping with friends",
        "purchased a gift",
        "bought accessories",
        "purchased a keyboard",
        "bought a computer mouse",
        "clothing shopping",
        "purchased electronic items",
        "bought stationery items",
        "shopping expenses",
        "purchased a new phone case",
        "bought home decorations"
    ],

    "Entertainment": [
        "movie ticket",
        "watched a movie",
        "netflix subscription",
        "amazon prime subscription",
        "concert ticket",
        "live music event",
        "video game purchase",
        "gaming recharge",
        "amusement park ticket",
        "theatre booking",
        "weekend entertainment",
        "sports event ticket",
        "outing with friends",
        "outing with friends and dancing",
        "dancing in the pub",
        "dancing at a pub",
        "pub outing with friends",
        "nightclub entry",
        "club entry fee",
        "dance party",
        "party with friends",
        "dj night",
        "music concert",
        "dance club",
        "weekend party",
        "birthday party celebration",
        "disco night",
        "going to a nightclub",
        "watching a live show",
        "arcade gaming",
        "bowling with friends",
        "karaoke night",
        "entertainment event",
        "playing video games",
        "movie streaming subscription",
        "comedy show ticket",
        "theme park visit",
        "festival ticket",
        "pub entry fee",
        "concert with friends"
    ],

    "Healthcare": [
        "doctor appointment",
        "hospital consultation",
        "medical checkup",
        "bought medicines",
        "pharmacy bill",
        "blood test charges",
        "health checkup",
        "dental treatment",
        "eye checkup",
        "hospital admission charges",
        "medical emergency expenses",
        "doctor consultation fee",
        "purchased vitamins prescribed by doctor",
        "laboratory test",
        "medical scan charges",
        "clinic visit",
        "health insurance payment",
        "physiotherapy session",
        "medical prescription",
        "hospital bill",
        "medical treatment",
        "dental cleaning",
        "eye glasses prescription",
        "healthcare expenses",
        "medical examination"
    ],

    "Education": [
        "college tuition fees",
        "school fees",
        "university fees",
        "semester examination fee",
        "online course payment",
        "programming course fee",
        "bought textbooks",
        "purchased study materials",
        "college admission fee",
        "exam registration fee",
        "coding bootcamp fee",
        "educational workshop",
        "technical certification fee",
        "library membership",
        "college laboratory fee",
        "tuition class payment",
        "online learning subscription",
        "educational books",
        "school uniform",
        "academic project expenses",
        "college semester fee",
        "training program fee",
        "competitive exam application",
        "study notes purchase",
        "education expenses"
    ],

    "Bills": [
        "electricity bill payment",
        "water bill payment",
        "internet bill",
        "wifi monthly bill",
        "mobile phone bill",
        "postpaid recharge",
        "prepaid mobile recharge",
        "gas bill payment",
        "cooking gas cylinder",
        "telephone bill",
        "broadband payment",
        "electricity charges",
        "water charges",
        "monthly utility bills",
        "dth recharge",
        "cable television bill",
        "maintenance bill",
        "internet subscription bill",
        "mobile network bill",
        "utility payment",
        "household electricity bill",
        "monthly wifi recharge",
        "power bill",
        "municipal water bill",
        "utility expenses"
    ],

    "Rent": [
        "monthly house rent",
        "paid apartment rent",
        "hostel room rent",
        "paying guest rent",
        "flat rent payment",
        "house rental payment",
        "monthly room rent",
        "office rent",
        "shop rental payment",
        "apartment lease payment",
        "paying guest accommodation rent",
        "hostel accommodation fee",
        "rented house payment",
        "monthly accommodation rent",
        "room rental charges",
        "house rent expenses",
        "apartment rent",
        "rental payment",
        "hostel monthly payment",
        "flat monthly rent",
        "rented room charges",
        "home rental expenses",
        "building rent",
        "monthly lease rent",
        "residential rent"
    ],

    "Travel": [
        "flight ticket booking",
        "airplane ticket",
        "hotel booking for vacation",
        "holiday trip expenses",
        "weekend trip expenses",
        "tour package booking",
        "vacation accommodation",
        "international trip",
        "travel insurance",
        "tourist attraction ticket",
        "travel agency payment",
        "resort booking",
        "holiday hotel stay",
        "sightseeing expenses",
        "trip accommodation",
        "vacation expenses",
        "travel booking",
        "flight reservation",
        "hotel reservation for trip",
        "travel expenses",
        "family vacation",
        "tourism expenses",
        "travel guide charges",
        "holiday package",
        "road trip accommodation"
    ],

    "Other": [
        "miscellaneous expenses",
        "donation to charity",
        "gift to friend",
        "personal expenses",
        "unexpected expense",
        "general payment",
        "membership fee",
        "charity contribution",
        "religious donation",
        "personal service payment",
        "unclassified expense",
        "other payment",
        "general household expense",
        "professional service charges",
        "miscellaneous payment",
        "personal spending",
        "small miscellaneous purchase",
        "community donation",
        "special contribution",
        "other expenses",
        "unknown payment",
        "general expense",
        "service charges",
        "personal contribution",
        "miscellaneous spending"
    ]
}


# ==========================================================
# 3. PREPARE TRAINING DATA
# ==========================================================

def prepare_training_data():

    descriptions = []
    categories = []

    for category, examples in training_data.items():

        for description in examples:

            descriptions.append(description)
            categories.append(category)

    return descriptions, categories


# ==========================================================
# 4. CREATE MACHINE LEARNING MODEL
# ==========================================================

def create_model():

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                lowercase=True,
                strip_accents="unicode",
                ngram_range=(1, 2),
                sublinear_tf=True,
                min_df=1,
                max_features=10000
            )
        ),

        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                C=2.0,
                random_state=42
            )
        )
    ])

    return pipeline


# ==========================================================
# 5. TRAIN AND SAVE MODEL
# ==========================================================

def train_model():

    print("Training expense categorization model...")

    descriptions, categories = prepare_training_data()

    new_model = create_model()

    new_model.fit(descriptions, categories)

    model_data = {
        "version": MODEL_VERSION,
        "model": new_model
    }

    joblib.dump(model_data, MODEL_PATH)

    print("Model training completed.")
    print("Model saved successfully.")

    return new_model


# ==========================================================
# 6. LOAD MODEL
# ==========================================================

def load_model():

    if os.path.exists(MODEL_PATH):

        try:

            saved_data = joblib.load(MODEL_PATH)

            if (
                isinstance(saved_data, dict)
                and saved_data.get("version") == MODEL_VERSION
                and "model" in saved_data
            ):

                print("Existing expense categorization model loaded.")

                return saved_data["model"]

        except Exception as error:

            print("Could not load existing model:", error)

    print("Training a new expense categorization model...")

    return train_model()
# Load the trained model when this file is imported
model = load_model()


# ==========================================================
# 7. KEYWORD-BASED CATEGORY DETECTION
# ==========================================================

def detect_category_by_keywords(description):

    text = re.sub(r"[^a-z0-9\s]", " ", description.lower())
    text = re.sub(r"\s+", " ", text).strip()

    # Entertainment: clear activity-related descriptions
    entertainment_patterns = [
        r"\bdanc(e|ing|ed)\b",
        r"\bnight ?club\b",
        r"\bdj night\b",
        r"\bdisco\b",
        r"\bkaraoke\b",
        r"\bmovie\b",
        r"\bcinema\b",
        r"\bconcert\b",
        r"\bvideo game\b",
        r"\bgaming\b",
        r"\bparty\b",
        r"\bpub entry\b",
        r"\bclub entry\b",
        r"\btheatre booking\b",
        r"\bamusement park\b",
        r"\blive show\b",
        r"\bbowling\b"
    ]

    # Food: explicit food-related descriptions
    food_patterns = [
        r"\bbiryani\b",
        r"\bpizza\b",
        r"\bburger\b",
        r"\brestaurant\b",
        r"\bgroceries\b",
        r"\bgrocery\b",
        r"\bfood delivery\b",
        r"\bswiggy\b",
        r"\bzomato\b",
        r"\bbreakfast\b",
        r"\blunch\b",
        r"\bdinner\b",
        r"\bvegetables\b",
        r"\bfruits\b",
        r"\bmilk\b",
        r"\bbakery\b",
        r"\bfood\b",
        r"\bsnacks\b",
        r"\bice cream\b"
    ]

    # Transport
    transport_patterns = [
        r"\buber\b",
        r"\bola\b",
        r"\bauto fare\b",
        r"\bbus fare\b",
        r"\bmetro ticket\b",
        r"\bpetrol\b",
        r"\bdiesel\b",
        r"\bfuel\b",
        r"\bcab fare\b",
        r"\btaxi fare\b",
        r"\bparking fee\b",
        r"\btoll\b",
        r"\bvehicle servicing\b",
        r"\bvehicle repair\b",
        r"\bbike repair\b"
    ]

    # Healthcare
    healthcare_patterns = [
        r"\bdoctor\b",
        r"\bhospital\b",
        r"\bmedicine\b",
        r"\bmedicines\b",
        r"\bpharmacy\b",
        r"\bmedical\b",
        r"\bclinic\b",
        r"\bdental\b",
        r"\bblood test\b",
        r"\bhealth checkup\b",
        r"\bphysiotherapy\b"
    ]

    # Education
    education_patterns = [
        r"\btuition\b",
        r"\bcollege fees\b",
        r"\bschool fees\b",
        r"\buniversity fees\b",
        r"\bexam fee\b",
        r"\bexamination fee\b",
        r"\bcourse fee\b",
        r"\btextbook\b",
        r"\bstudy material\b",
        r"\bcertification\b",
        r"\beducational\b",
        r"\bbootcamp\b"
    ]

    # Rent
    rent_patterns = [
        r"\bhouse rent\b",
        r"\broom rent\b",
        r"\bhostel rent\b",
        r"\bflat rent\b",
        r"\bapartment rent\b",
        r"\bmonthly rent\b",
        r"\bpaying guest rent\b",
        r"\brental payment\b",
        r"\boffice rent\b"
    ]

    # Bills
    bills_patterns = [
        r"\belectricity bill\b",
        r"\bwater bill\b",
        r"\binternet bill\b",
        r"\bwifi bill\b",
        r"\bmobile bill\b",
        r"\bphone bill\b",
        r"\bgas bill\b",
        r"\bbroadband\b",
        r"\bdth recharge\b",
        r"\butility bill\b"
    ]

    # Travel
    travel_patterns = [
        r"\bflight ticket\b",
        r"\bflight booking\b",
        r"\bhotel booking\b",
        r"\bvacation\b",
        r"\bholiday trip\b",
        r"\btour package\b",
        r"\bresort booking\b",
        r"\binternational trip\b",
        r"\btravel insurance\b",
        r"\bsightseeing\b",
        r"\btravel expenses\b"
    ]

    # Shopping
    shopping_patterns = [
        r"\bshopping\b",
        r"\bbought clothes\b",
        r"\bnew shoes\b",
        r"\bpurchased shoes\b",
        r"\bnew shirt\b",
        r"\bnew dress\b",
        r"\bhandbag\b",
        r"\bheadphones\b",
        r"\bmobile phone\b",
        r"\blaptop\b",
        r"\bcosmetics\b",
        r"\bskincare\b",
        r"\bsunglasses\b",
        r"\baccessories\b",
        r"\bamazon shopping\b",
        r"\bflipkart shopping\b"
    ]

    rules = [
        ("Entertainment", entertainment_patterns),
        ("Food", food_patterns),
        ("Transport", transport_patterns),
        ("Healthcare", healthcare_patterns),
        ("Education", education_patterns),
        ("Rent", rent_patterns),
        ("Bills", bills_patterns),
        ("Travel", travel_patterns),
        ("Shopping", shopping_patterns)
    ]

    for category, patterns in rules:

        for pattern in patterns:

            if re.search(pattern, text):

                return category

    return None


# ==========================================================
# 8. PREDICT EXPENSE CATEGORY
# ==========================================================

def predict_category(description):

    if not isinstance(description, str):

        raise ValueError(
            "Expense description must be text."
        )

    description = description.strip()

    if not description:

        raise ValueError(
            "Please enter an expense description."
        )

    # First check clear keyword patterns
    keyword_category = detect_category_by_keywords(description)

    if keyword_category:

        return {
            "category": keyword_category,
            "confidence": 100.0,
            "method": "Keyword-based detection"
        }

    # If no clear keyword is found, use machine learning
    probabilities = model.predict_proba([description])[0]

    prediction = model.predict([description])[0]

    confidence = max(probabilities) * 100

    confidence = max(0.0, min(confidence, 100.0))

    return {
        "category": prediction,
        "confidence": round(confidence, 2),
        "method": "Machine learning"
    }


# ==========================================================
# 9. GET ALL CATEGORY NAMES
# ==========================================================

def get_categories():

    return list(training_data.keys())


# ==========================================================
# 10. TEST THE MODEL
# ==========================================================

if __name__ == "__main__":

    test_expenses = [

        "Chicken biryani",
        "Uber ride to college",
        "Bought new shoes",
        "Electricity bill payment",
        "Movie ticket",
        "Doctor appointment",
        "College tuition fees",
        "Monthly house rent",
        "Flight ticket booking",
        "Internet bill payment",

        "Outing with friends and dancing in the pub",
        "Dancing at nightclub",
        "Party with friends",
        "DJ night",
        "Dinner with friends",
        "Pub food",
        "Petrol for my bike",
        "Bought a new laptop",
        "Netflix subscription",
        "Hotel booking for vacation",
        "Medical checkup",
        "Online programming course"
    ]

    print("\nEXPENSE CATEGORY PREDICTION")
    print("=" * 65)

    for expense in test_expenses:

        result = predict_category(expense)

        print(
            f"{expense:45} -> "
            f"{result['category']:15} "
            f"({result['confidence']}%)"
        )

        print(f"{'':45}    Method: {result['method']}")

    print("=" * 65)
