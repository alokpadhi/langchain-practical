from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_ollama import ChatOllama
from langchain_tavily import TavilySearch
from pydantic import BaseModel, Field
from typing import List
 
load_dotenv()

class Source(BaseModel):
    """schema for a source used by the model
    """
    url: str = Field(description="the url of the source")

class AgentResponse(BaseModel):
    """schema for agent response with the answer and sources"""
    answer: str = Field(description="the agent's answer to the query")
    source: List[Source] = Field(default_factory=list, description="list of source to generate the answer")
llm = ChatOllama(model="llama3.2")
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)


def main():
    result = agent.invoke({"messages": HumanMessage(content="search for 3 job posting for AI engineer in bengaluru on Linkedin.")})
    print(result)
if __name__ == "__main__":
    main()