import requests

BASE_URL = "http://127.0.0.1:8000"

def test_root():
    res = requests.get(f"{BASE_URL}/")
    print("=== GET / ===")
    print(res.json(), "\n")

def test_health():
    res = requests.get(f"{BASE_URL}/health")
    print("=== GET /health ===")
    print(res.json(), "\n")

def test_generate(prompt, max_length=100, num_sequences=1):
    payload = {
        "prompt": prompt,
        "max_length": max_length,
        "num_sequences": num_sequences,
    }
    res = requests.post(f"{BASE_URL}/predict", json=payload)
    data = res.json()
    print(f"=== POST /predict ===")
    print(f"Prompt: '{prompt}'")
    for r in data.get("results", []):
        print(f"[{r['sequence']}] Generated: {r['generated_only']}")
    print(f"Time: {data.get('processing_time_ms')} ms\n")

def test_errors():
    # Test prompt rỗng
    res = requests.post(f"{BASE_URL}/predict", json={"prompt": ""})
    print("=== Test prompt rỗng ===")
    print(res.status_code, res.json(), "\n")

    # Test thiếu field prompt
    res = requests.post(f"{BASE_URL}/predict", json={})
    print("=== Test thiếu field prompt ===")
    print(res.status_code, res.json(), "\n")

    # Test prompt quá ngắn
    res = requests.post(f"{BASE_URL}/predict", json={"prompt": "Hi"})
    print("=== Test prompt quá ngắn ===")
    print(res.status_code, res.json(), "\n")

if __name__ == "__main__":
    test_root()
    test_health()

    # Test case 1: Sinh 1 đoạn văn
    test_generate(
        prompt="Artificial intelligence is",
        max_length=100,
        num_sequences=1,
    )

    # Test case 2: Sinh 2 đoạn văn cùng lúc
    test_generate(
        prompt="The future of technology",
        max_length=80,
        num_sequences=2,
    )

    test_errors()