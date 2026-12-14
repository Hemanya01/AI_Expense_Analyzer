
from recommendations import generate_recommendations

print("\nTesting AI Expense Recommendations")
print("=" * 40)

result = generate_recommendations()

print("\nRecommendation Results:")
print(result)

if isinstance(result, dict):
    print("\nMessage:", result.get("message", "No message"))
    print("Recommendations:", result.get("recommendations", []))
    print("Potential Savings:", result.get("potential_savings", 0))
    print("Total Spending:", result.get("total_spending", 0))

print("\nRecommendation Testing Completed!")
