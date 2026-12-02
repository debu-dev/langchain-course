from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
import langchain.chat_models as chat_models
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage, ChatMessage, ToolMessage
from langsmith import traceable
from pydantic import ValidationError

MAX_ITERATIONS = 10
MODEL_GEMMA = "gemma4"
MODEL_ORNITH = "ornith"



# TOOLS DECORATOR

@tool
def get_product_price(product: str) -> float:
    """
    Tool that returns the price of a product.
    product: The name of the product.
    Returns: The price of the product.
    """
    print(f" ---Executing get_product_price for product: {product}")
    return {"phone": 200, "tablet": 300, "laptop": 100}.get(product.lower(), 0.0)


@tool
def apply_discount(price: float, discount: str) -> float:
    """
    Tool that applies a discount to a price.
    price: The original price.
    discount: The discount to apply (e.g. "student", "loyalty", "clearance").
    Returns: The discounted price.
    """
    print(f" ---Executing apply_discount for price: {price} and discount: {discount}")
    discount_tiers = {"student": 10, "loyalty": 20, "clearance": 30}
    discount_percentage = discount_tiers.get(discount.lower(), 0)
    return round(price * (1 - discount_percentage / 100), 2)


@traceable(name="run_agent")
def run_agent(query: str):
    tools = [get_product_price, apply_discount]
    tools_dict = {tool.name: tool for tool in tools}
    model = init_chat_model("ollama:" + MODEL_ORNITH, temperature=0)
    llm = model.bind_tools(tools)


    print(f" ---Executing run_agent with query: {query}")
    messages = [
        SystemMessage(content="You are a helpful assistant that can provide product prices and apply discounts."
                              "STRICT RULE --- \n\n"
                              " 1. Use the tools provided to answer the user's query."
                              " 2. you must call the get_product_price tool to get the price of a product, please follow the param names and types exactly as defined in the tool."
                              " 3. you must call the apply_discount tool to apply a discount to a price, please follow the param names and types exactly as defined in the tool."),

        HumanMessage(content=query)
    ]

    try:
        for iteration in range(MAX_ITERATIONS):
            print(f" ---Iteration {iteration + 1} ---")
            ai_message = llm.invoke(messages)
            tool_calls = ai_message.tool_calls

            if not tool_calls:
                print(f" ---AI Response: {ai_message.content}")
                return ai_message.content

            tool_call = tool_calls[0]
            print(f" ---Tool Call Detected: {tool_call}")
            tool_name = tool_call.get("name")
            tool_args = tool_call.get("args")
            tool_id = tool_call.get("id")

            print(f" ---Tool Call: {tool_name} with args: {tool_args} and id: {tool_id}")

            tool = tools_dict.get(tool_name)
            if tool is None:
                raise ValueError(f"Tool {tool_name} not found.")
            observation = tool.invoke(tool_args)
            print(f" ---Observation: {observation}")

            messages.append(ai_message)
            messages.append(ToolMessage(content=str(observation), tool_call_id=tool_id))
    except ValidationError as error:
        print(f" ---Tool input validation failed: {error}")
        raise

    print(" ---Error: Maximum iterations reached without a final answer.")
    return None


if __name__ == "__main__":
    print(f" ---Executing run_agent (.bind_tools)")
    print()
    run_agent("What is the price of a phone with a loyalty discount?")
