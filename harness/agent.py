import os 
from dotenv import load_dotenv
from pathlib import Path
from mistralai import extra
from openai import OpenAI
import json

load_dotenv()
from harness.tools import registry
from harness.memory import load_agents_md

from harness.config import MODEL, STEP_BUDGET

#MODEL = os.environ.get("model", "gpt-4o-mini")

SYSTEM_PROMPT = (Path(__file__).parent / "prompts" / "system.txt").read_text()

#system prmpt is first integration to the llm

# The synthetic system message injected when the step budget is exceeded.
# It tells the model why it's being asked to stop and what shape its
# response should take.
BUDGET_HIT_MESSAGE = """\
You've reached the step budget for this turn (25 tool calls). Do not make
any more tool calls. Instead, respond directly to the user with:

1. What you accomplished in this turn.
2. What remains to be done.
3. What the user should ask next to continue the work.

Your response will be the final message for this turn. The user will
reply to it and you can continue from there.
"""


client = OpenAI(
    base_url=os.environ.get("OPENROUTER_API_BASE_URL"),
    api_key=os.environ["OPENROUTER_API_KEY"],
)

EXTRA_BODY = {"thinking":{"type":"disabled"}}

def run():

    """
    Run the agents conversation loop until user quits
    """
    #the conversation history. This is the entire memeory for the agent
    #every turn we append the to it and send whole thing to model

    agents_md = load_agents_md()

    messages = [
        {"role":"system","content":SYSTEM_PROMPT},
         {"role":"system","content":agents_md}
    ]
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

        # Full ReAct dispatch loop — replaces the single-round dispatch   
        step_count = 0

        while True:

            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=registry.get_schemas(),
            )
            message = response.choices[0].message

            if not message.tool_calls:
                break

            if step_count >= STEP_BUDGET:
                messages.append({"role": "system", "content": BUDGET_HIT_MESSAGE})
                response = client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    tools=registry.get_schemas(),
                    tool_choice="none",
                )
                message = response.choices[0].message
                break

            messages.append(message)

            for call in message.tool_calls:
                arguments = json.loads(call.function.arguments)
                result = registry.dispatch(call.function.name, arguments)
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": result,
                })

            step_count += 1

        # After the loop: `message.content` should have real text. If it
        # doesn't, something unexpected happened (rare API edge case or a
        # bug in the loop termination logic). Raise loudly rather than
        # silently substituting a placeholder — silent fallbacks hide real
        # problems and were exactly the 3.3 None-content workaround we're
        # now removing.
        if not message.content:
            raise RuntimeError(
                "Loop terminated but message.content is empty. "
                "This shouldn't happen — check the API response and the "
                "termination logic."
            )
        
        assistant_text = message.content
        messages.append({"role": "assistant", "content": assistant_text})

        print(f"\nagent > {assistant_text}\n")                             
        

if __name__ == "__main__":
    run()



