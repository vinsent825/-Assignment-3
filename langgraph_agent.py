"""
langgraph_agent.py
Autonomous Multi-Doc Financial Analyst

This file implements:
  - Task A (Legacy): ReAct Agent with proper prompt template
  - Task B (Router): Intelligent routing to apple/tesla/both/none
  - Task C (Grader): Binary relevance grading of retrieved documents
  - Task D (Rewriter): Query rewriting for better retrieval
  - Task E (Generator): Final answer generation with source citations

Author: vinsent825
"""

import os
import json
from typing import Annotated, List, TypedDict, Literal
from langgraph.graph import END, StateGraph
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_chroma import Chroma
from termcolor import colored
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from config import get_embeddings, get_llm, DATA_FOLDER, DB_FOLDER, FILES


# ==============================================================================
# Generic Retry Logic (Provider agnostic)
# ==============================================================================
retry_logic = retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type(Exception)
)


# ==============================================================================
# Initialize Vector DBs
# ==============================================================================
def initialize_vector_dbs():
    embeddings = get_embeddings()
    retrievers = {}
    for key in FILES.keys():
        persist_dir = os.path.join(DB_FOLDER, key)
        if os.path.exists(persist_dir):
            vectorstore = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
            retrievers[key] = vectorstore.as_retriever(search_kwargs={"k": 6})
        else:
            print(colored(f"❌ Error: Database for '{key}' not found!", "red"))
            print(colored(f"⚠️ Please run 'python build_rag.py' first.", "yellow"))
            continue
    return retrievers


RETRIEVERS = initialize_vector_dbs()


# ==============================================================================
# LangGraph State Definition
# ==============================================================================
class AgentState(TypedDict):
    question: str
    documents: str
    generation: str
    search_count: int
    needs_rewrite: str


# ==============================================================================
# Task B: Intelligent Router (retrieve_node)
# ==============================================================================
@retry_logic
def retrieve_node(state: AgentState):
    """
    Task B: Intelligent Router
    Uses LLM to classify the user's question into one of four categories:
    ["apple", "tesla", "both", "none"], then retrieves from the corresponding
    vector store(s).
    """
    print(colored("--- 🔍 RETRIEVING ---", "blue"))
    question = state["question"]
    llm = get_llm()

    # ---- Router Prompt: classify query to data source ----
    options = list(FILES.keys()) + ["both", "none"]
    router_prompt = f"""You are a financial document routing expert.
Your task is to analyze the user's question and determine which company's 
financial data is needed to answer it.

Rules:
- If the question mentions Apple, iPhone, iPad, Mac, App Store, Tim Cook, 
  or Apple-specific financial terms → "apple"
- If the question mentions Tesla, Elon Musk, electric vehicles (EV), 
  Cybertruck, Autopilot, Tesla Energy, or Tesla-specific terms → "tesla"
- If the question asks to COMPARE Apple and Tesla, or mentions BOTH 
  companies, or asks about both → "both"
- If the question is unrelated to both companies → "none"

Output ONLY valid JSON: {{"datasource": "<one of: {', '.join(options)}>"}}

User Question: {question}"""

    try:
        response = llm.invoke(router_prompt)
        content = response.content.strip()
        # Handle markdown-wrapped JSON
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        res_json = json.loads(content)
        target = res_json.get("datasource", "both").lower()
        # Validate
        if target not in options:
            target = "both"
    except Exception as e:
        print(colored(f"⚠️ Router parsing error: {e}. Defaulting to 'both'.", "yellow"))
        target = "both"

    print(colored(f"🎯 Routing to: {target}", "cyan"))

    # ---- Retrieve documents from the selected vector store(s) ----
    docs_content = ""
    targets_to_search = []

    if target == "none":
        docs_content = "[No relevant financial data source found for this query.]"
    elif target == "both":
        targets_to_search = list(FILES.keys())
    elif target in FILES:
        targets_to_search = [target]
    else:
        targets_to_search = list(FILES.keys())

    for t in targets_to_search:
        if t in RETRIEVERS:
            docs = RETRIEVERS[t].invoke(question)
            source_name = t.capitalize()
            docs_content += f"\n\n[Source: {source_name} 10-K]\n"
            docs_content += "\n".join([d.page_content for d in docs])

    return {"documents": docs_content, "search_count": state["search_count"] + 1}


# ==============================================================================
# Task C: Relevance Grader (grade_documents_node)
# ==============================================================================
@retry_logic
def grade_documents_node(state: AgentState):
    """
    Task C: Binary Judge
    Evaluates if the retrieved documents are relevant to the user's question.
    Output 'yes' → proceed to generate; 'no' → trigger rewrite.
    """
    print(colored("--- ⚖️ GRADING ---", "yellow"))
    question = state["question"]
    documents = state["documents"]
    llm = get_llm()

    system_prompt = """You are a relevance grader for financial document retrieval.
Your job is to determine whether the retrieved document context contains 
information that could help answer the user's question.

Grading criteria:
- If the documents contain financial figures, tables, or statements from the 
  correct company that relate to the user's question → 'yes'
- If the documents contain financial data from the correct company, even if 
  the exact data point isn't perfectly matching, but could provide useful 
  context for answering → 'yes'
- If the documents are about a completely different company or contain 
  no financial data at all → 'no'

Be LENIENT: if there is ANY useful financial information from the right company, 
answer 'yes'. Only answer 'no' if the documents are completely irrelevant.

You MUST answer with ONLY one word: 'yes' or 'no'. No explanation."""

    msg = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"Retrieved document context:\n\n{documents}\n\nUser question: {question}")
    ]
    response = llm.invoke(msg)
    content = response.content.strip().lower()

    # Robust parsing: look for yes/no
    if "yes" in content:
        grade = "yes"
    else:
        grade = "no"

    print(f"   Relevance Grade: {grade}")
    return {"needs_rewrite": grade}


# ==============================================================================
# Task E: Final Generator (generate_node)
# ==============================================================================
@retry_logic
def generate_node(state: AgentState):
    """
    Task E: Final Generator
    Synthesizes the final answer using retrieved context.
    - Strictly cites sources (e.g., [Source: Apple 10-K])
    - If info is missing, honestly states "I don't know"
    - Always answers in English
    """
    print(colored("--- ✍️ GENERATING ---", "green"))
    question = state["question"]
    documents = state["documents"]
    llm = get_llm()

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a professional financial analyst assistant. 
Your task is to answer the user's question based STRICTLY on the provided context.

CRITICAL RULES:
1. LANGUAGE: Your Final Answer MUST be in English, even if the question is in Chinese.
2. ACCURACY: Only use information explicitly stated in the context. 
   Do NOT infer, guess, or hallucinate numbers.
3. YEAR PRECISION - THIS IS EXTREMELY IMPORTANT:
   Financial tables typically have columns arranged as: 2024 | 2023 | 2022
   (newest year on the LEFT or sometimes on the RIGHT).
   
   CRITICAL: When you see a row of numbers like "78,512  77,063  71,462", 
   the FIRST number is typically for the MOST RECENT year (2024).
   
   - Tesla's fiscal year ends December 31. When asked about "2024", use the 
     column for "Year Ended December 31, 2024".
   - Apple's fiscal year ends late September. When asked about "2024", use the 
     column for the fiscal year ended September 28, 2024.
   
   ALWAYS verify: look at the column headers in the context to determine 
   which number belongs to which year. Do NOT guess the column order.
   If the context shows "2024  2023  2022" as headers, the first data column 
   is 2024.
   
4. CITATIONS: Always cite your source in brackets, e.g., [Source: Apple 10-K] 
   or [Source: Tesla 10-K].
5. HONESTY: If the specific information requested is NOT found in the context, 
   you MUST say "Based on the provided documents, this information is not available. 
   I don't know." Do NOT make up numbers.
6. COMPLETENESS: When providing financial figures, include the exact numbers 
   from the documents and specify the unit (millions, billions, etc.).
7. MULTIPLE SOURCES: When the context contains data from BOTH Apple and Tesla, 
   make sure to extract and present data from BOTH companies in your answer.

Context:
{context}"""),
        ("human", "{question}"),
    ])

    chain = prompt | llm
    response = chain.invoke({"context": documents, "question": question})
    return {"generation": response.content}


# ==============================================================================
# Task D: Query Rewriter (rewrite_node)
# ==============================================================================
@retry_logic
def rewrite_node(state: AgentState):
    """
    Task D: Query Rewriter
    If the Grader returns 'no', rewrites the original question to be more 
    specific or use better financial terminology for improved retrieval.
    """
    print(colored("--- 🔄 REWRITING QUERY ---", "red"))
    question = state["question"]
    llm = get_llm()

    rewrite_prompt = f"""You are a financial search query optimization expert.
The previous search for the question below returned irrelevant results.

Original Question: {question}

Your task is to rewrite this question to improve retrieval from financial 
documents (10-K annual reports). Apply these strategies:
1. Replace vague terms with precise financial terminology:
   - "how much did they spend" → "total operating expenses" or "R&D expenses"
   - "revenue" → "Total net sales" or "Total revenues"
   - "profit" → "Net income" or "Operating income"
   - "spent on new tech" → "Research and Development expenses"
2. Include the company name explicitly (Apple Inc. or Tesla Inc.)
3. Specify the fiscal year (e.g., "fiscal year 2024" or "FY2024")
4. Use terms commonly found in SEC 10-K filings

Output ONLY the rewritten question text, nothing else."""

    response = llm.invoke(rewrite_prompt)
    new_query = response.content.strip()
    # Remove quotes if the LLM wrapped the query in them
    new_query = new_query.strip('"').strip("'")
    print(f"   New Question: {new_query}")
    return {"question": new_query}


# ==============================================================================
# LangGraph Workflow Construction
# ==============================================================================
def build_graph():
    """Build the LangGraph workflow with conditional edges."""
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("grade_documents", grade_documents_node)
    workflow.add_node("generate", generate_node)
    workflow.add_node("rewrite", rewrite_node)

    # Set entry point
    workflow.set_entry_point("retrieve")

    # Linear edge: retrieve → grade
    workflow.add_edge("retrieve", "grade_documents")

    # Conditional edge: grade → generate OR rewrite
    def decide_to_generate(state):
        if state["needs_rewrite"] == "yes":
            return "generate"
        else:
            # If max retries reached, generate anyway
            if state["search_count"] > 2:
                print(colored("   (Max retries reached, generating anyway...)", "yellow"))
                return "generate"
            return "rewrite"

    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "generate": "generate",
            "rewrite": "rewrite"
        },
    )

    # Rewrite loops back to retrieve
    workflow.add_edge("rewrite", "retrieve")

    # Generate ends the workflow
    workflow.add_edge("generate", END)

    return workflow.compile()


def run_graph_agent(question: str) -> str:
    """Run the LangGraph agent and return the final answer."""
    app = build_graph()
    inputs = {
        "question": question,
        "search_count": 0,
        "needs_rewrite": "no",
        "documents": "",
        "generation": ""
    }
    result = app.invoke(inputs)
    return result["generation"]


# ==============================================================================
# Task A: Legacy ReAct Agent (LangChain)
# ==============================================================================
def run_legacy_agent(question: str) -> str:
    """
    Task A: LangChain ReAct Agent
    Constructs a text prompt that forces the LLM to follow the ReAct 
    (Reasoning + Acting) loop until it finds the answer.
    
    The prompt satisfies:
    1. Technical Requirements: {tools}, {tool_names}, {input}, {agent_scratchpad}
    2. Structural Requirements: Question/Thought/Action/Action Input/Observation/Final Answer
    3. Behavioral Constraints: English only, year precision, honesty
    """
    print(colored("--- 🤖 RUNNING LEGACY AGENT (ReAct) ---", "magenta"))
    from langchain.agents import AgentExecutor, create_react_agent
    from langchain.tools.retriever import create_retriever_tool
    from langchain.tools.render import render_text_description

    # Create retriever tools for each company
    tools = []
    for key, retriever in RETRIEVERS.items():
        tools.append(create_retriever_tool(
            retriever,
            f"search_{key}_financials",
            f"Searches and returns relevant financial data from {key.capitalize()}'s "
            f"10-K annual report (fiscal year 2024). Use this tool when the question "
            f"is about {key.capitalize()}'s revenue, expenses, income, assets, "
            f"liabilities, or any other financial metrics."
        ))

    if not tools:
        return "System Error: No retriever tools available. Please run build_rag.py first."

    llm = get_llm()

    # ======================================================================
    # Task A: ReAct Prompt Template
    # ======================================================================
    template = """You are a professional financial analyst assistant with access to 
financial document search tools. Your job is to answer questions about Apple and 
Tesla's financial data from their 10-K annual reports.

CRITICAL BEHAVIORAL RULES:
1. ENGLISH ONLY: Your Final Answer MUST always be in English, regardless of the 
   language of the question.
2. YEAR PRECISION: Financial tables contain data for multiple years (2024, 2023, 2022). 
   Be EXTREMELY careful to read the correct year's column. When the user asks about 
   "2024", make sure you are looking at the 2024 column, NOT 2023 or 2022.
3. HONESTY: If you cannot find the exact figure after searching, say "I don't know" 
   or "The information is not available in the provided documents." 
   NEVER guess or fabricate numbers.
4. CITATIONS: Always cite the source in your Final Answer, 
   e.g., [Source: Apple 10-K] or [Source: Tesla 10-K].
5. SEARCH STRATEGY: If a question involves BOTH Apple and Tesla, search BOTH 
   tools separately and combine the results.

You have access to the following tools:

{tools}

Use the following format strictly:

Question: the input question you must answer
Thought: I should reason about what to do. Which company is this about? 
         What specific financial metric is being asked? Which tool should I use?
Action: the action to take, must be one of [{tool_names}]
Action Input: the specific search query to send to the tool
Observation: the result returned by the tool (provided by the system)
... (this Thought/Action/Action Input/Observation cycle can repeat N times)
Thought: I now have enough information to provide the final answer. 
         Let me verify the year and numbers are correct.
Final Answer: the final answer to the original input question, in English, 
              with source citations.

IMPORTANT: If after searching you cannot find the specific data requested, 
your Final Answer should honestly state that the information is not available.

Begin!

Question: {input}
Thought: {agent_scratchpad}"""

    prompt = PromptTemplate.from_template(template)
    prompt = prompt.partial(
        tools=render_text_description(tools),
        tool_names=", ".join([t.name for t in tools])
    )

    agent = create_react_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=8
    )

    try:
        result = agent_executor.invoke({"input": question})
        return result["output"]
    except Exception as e:
        return f"Legacy Agent Error: {e}"


# ==============================================================================
# Main (for standalone testing)
# ==============================================================================
if __name__ == "__main__":
    print(colored("=" * 60, "cyan"))
    print(colored("  Autonomous Multi-Doc Financial Analyst", "cyan"))
    print(colored("=" * 60, "cyan"))

    test_questions = [
        "What was Apple's Total Net Sales for fiscal year 2024?",
        "What were Tesla's R&D expenses in 2024?",
        "Compare Apple and Tesla's R&D expenses in 2024. Who spent more?",
    ]

    print("\n--- Testing LangGraph Agent ---")
    for q in test_questions:
        print(f"\nQ: {q}")
        answer = run_graph_agent(q)
        print(f"A: {answer}")
        print("-" * 50)
