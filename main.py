from detector import detect_phishing

print("🔍 Phishing URL Detector")

while True:
    url = input("\nEnter URL (or type exit): ")

    if url.lower() == "exit":
        break

    result, reasons, score = detect_phishing(url)

    print("\nRisk Score:", score)
    print("Result:", result)

    if reasons:
        print("Reasons:")
        for r in reasons:
            print("-", r)

