import os 
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = os.environ.get("model", "gpt-4o-mini")

client = OpenAI(
    base_url=os.environ.get("OPENROUTER_API_BASE_URL"),
    api_key=os.environ["OPENROUTER_API_KEY"],
)

def run():

    """
    Run the agents conversation loop until user quits
    """
    #the conversation history. This is the entire memeory for the agent
    #every turn we append the to it and send whole thing to model

    messages = []
    print("welcome to the agent conversation loop. Type 'quit' to exit.")

    while True:

        #get user input
        user_input = input("You: ").strip()

        #leave the loop if user types 'quit'
        if user_input.lower() in ("quit", "exit"):
            print("Exiting the conversation loop. Goodbye!")
            break

        #if user input is empty, prompt them to enter a message
        if user_input == "":
            print("Please enter a message or type 'quit' to exit.")
            continue

        messages.append({"role":"user",
                         "content":user_input})

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
        )

        #get the model's response
        assistant_response = response.choices[0].message.content

        #append the model's response to the conversation history
        messages.append({"role":"assistant",
                         "content":assistant_response})
        print(f"Assistant: {assistant_response}")

if __name__ == "__main__":
    run()



