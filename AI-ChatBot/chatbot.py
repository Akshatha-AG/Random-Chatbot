from transformers import pipeline

def run_chatbot():
    chatbot = pipeline(
        "text-generation",
        model="microsoft/DialoGPT-small",
        device=-1  # CPU
    )

    print("🤖 AI Chatbot (type 'exit' to quit)\n")
    while True:
        user = input("You: ")
        if user.lower() in ["exit", "quit"]:
            print("Bot: Goodbye! 👋")
            break

        response = chatbot(
            user,
            max_new_tokens=100,
            truncation=True,
            pad_token_id=50256,  # prevents warnings
            do_sample=True,      # adds variation
            top_k=50,            # sample from top 50 tokens
            top_p=0.95,          # nucleus sampling
            temperature=0.7      # controls randomness
        )

        print("Bot:", response[0]['generated_text'])

if __name__ == "__main__":
    run_chatbot()
