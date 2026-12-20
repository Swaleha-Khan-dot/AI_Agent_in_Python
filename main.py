from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_classic.agents import create_tool_calling_agent, AgentExecutor
from tools import search_tool, wiki_tool, save_tool, save_to_txt

load_dotenv()

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# Or if you're using OpenAI or Anthropic, swap the line above for:
# llm = ChatAnthropic(model="claude-3-5-sonnet-20241022")
# llm = ChatOpenAI(model="gpt-4o-mini")
#llm = ChatOllama(    model="qwen2.5:7b",     temperature=0,)

parser = PydanticOutputParser(pydantic_object=ResearchResponse)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a research assistant that will help generate a research paper.
            Answer the user query and use neccessary tools.
            Wrap the output in this format and provide no other text\n{format_instructions}
            """,
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())

tools = [search_tool, wiki_tool, save_tool]
agent = create_tool_calling_agent(
    llm=llm,
    prompt=prompt,
    tools=tools,
)

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
query = input("What can i help you research? ")
raw_response = agent_executor.invoke({"query": query})

def extract_output_text(raw_output) -> str:
    if isinstance(raw_output, str):
        text = raw_output
    elif isinstance(raw_output, list):
        parts = []
        for block in raw_output:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        text = "\n".join(parts)
    else:
        text = str(raw_output)

    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text

try:
    output_text = extract_output_text(raw_response.get("output"))
    structured_response = parser.parse(output_text)
    print(structured_response)

    full_text = (
        f"Topic: {structured_response.topic}\n\n"
        f"Summary:\n{structured_response.summary}\n\n"
        f"Full Report:\n{structured_response.full_report}\n\n"
        f"Sources:\n" + "\n".join(f"- {s}" for s in structured_response.sources) + "\n\n"
        f"Tools Used: {', '.join(structured_response.tools_used)}"
    )
    save_to_txt(full_text)
except Exception as e:
    print("Error parsing response", e, "Raw Response - ", raw_response)
