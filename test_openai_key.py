import os
from openai import OpenAI
import openai

def test_api_key_and_list_models():
    # Get API key from environment
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("❌ OPENAI_API_KEY not set. Please export it first.")
        return

    client = OpenAI(api_key=api_key)

    try:
        # List all models as a test of key validity
        models = client.models.list()
        print("✅ API key is valid! Available models:")
        for m in models.data:
            print(" -", m.id)

    except openai.error.AuthenticationError:
        print("❌ Invalid API key. Please check your key.")
    except openai.error.OpenAIError as e:
        print(f"❌ OpenAI API error: {e}")
    except Exception as e:
        print(f"❌ Some other error occurred: {e}")


if __name__ == "__main__":
    test_api_key_and_list_models()
