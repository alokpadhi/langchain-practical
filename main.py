from dotenv import load_dotenv
from langchain.tools import tool
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.callbacks import Bas

load_dotenv()

@tool
def get_text_length(text: str) -> int:
    """Returns the length of the text by chracters

    Args:
        text (str): the input text

    Returns:
        int: length of the input text
    """
    text = text.strip("'\n").strip('"')
    return len(text)

if __name__ == "__main__":
    print(f"ReAct agent in action...")
    tools = [get_text_length]

    template = """Answer the following questions as best you can. You have access to the following tools:

                {tools}

                Use the following format:

                Question: the input question you must answer
                Thought: you should always think about what to do
                Action: the action to take, should be one of [{tool_names}]
                Action Input: the input to the action
                Observation: the result of the action
                ... (this Thought/Action/Action Input/Observation can repeat N times)
                Thought: I now know the final answer
                Final Answer: the final answer to the original input question

                Begin!

                Question: {input}
                Thought:
            """
    prompt = PromptTemplate.from_template(template=template).partial(
        tools="\n".join([f"{tool.name}: {tool.description}" for tool in tools]), tool_names=", ".join([t.name for t in tools]))
    
    llm = ChatOllama(model="llama3.2", temperature=0, stop=["\nObservation"])

    agent = {"input": lambda x: x["input"]} | prompt | llm | StrOutputParser()

    result = agent.invoke({"input": "what is the length of 'Cat' in chracters?"})

    print(result)