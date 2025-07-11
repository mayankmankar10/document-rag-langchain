import openai
import os

# --- CONFIGURATION ---
OPENAI_API_KEY = "YOUR_OPENAI_API_KEY"  # <-- Replace with your key
OUTPUT_FILE = "context_generation_output.txt"

openai_api_key = OPENAI_API_KEY

def generate_contextual_answer(query, chunks):
    """
    Given a user query and a list of top chunk texts, generate a synthesized answer using OpenAI GPT-4o.
    :param query: str, the user's question
    :param chunks: list of str, the top-N relevant chunk texts
    :return: str, the LLM's answer
    """
    context = "\n\n".join(chunks)
    prompt = f"""You are an expert assistant. Use the following context to answer the user's question.

Context:
{context}

Question: {query}
Answer:"""
    try:
        response = openai.ChatCompletion.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=512,
            temperature=0.2
        )
        llm_answer = response['choices'][0]['message']['content']
    except Exception as e:
        print(f"Error during OpenAI completion: {e}")
        llm_answer = "[OpenAI completion failed]"
    return llm_answer

if __name__ == "__main__":
    # --- Example usage ---
    # Simulate top chunks and a query (replace with actual pipeline integration)
    user_query = "What are the success stories of Ashnik?"
    top_chunks = [
        "Ashnik helped a major bank modernize its data infrastructure, resulting in a 40% reduction in query times.",
        "A leading retailer partnered with Ashnik to implement cloud-native analytics, boosting sales forecasting accuracy.",
        "Ashnik's solutions enabled a telecom company to scale its customer insights platform to millions of users."
    ]
    answer = generate_contextual_answer(user_query, top_chunks)
    print("\nLLM Response:\n", answer)

    # --- Save output to file ---
    output_lines = []
    output_lines.append("\n" + "="*80)
    output_lines.append(f"Query: {user_query}")
    output_lines.append("Top Chunks:")
    for i, chunk in enumerate(top_chunks, 1):
        output_lines.append(f"\nChunk {i}:\n{chunk}")
    output_lines.append("\nLLM Response:\n" + answer)
    with open(OUTPUT_FILE, "a", encoding="utf-8") as f:
        f.write("\n".join(output_lines) + "\n") 