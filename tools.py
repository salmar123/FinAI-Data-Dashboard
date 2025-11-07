import json
import requests
from datetime import datetime
import streamlit as st

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import StreamlitChatMessageHistory

SECTORS_API_KEY = st.secrets["SECTORS_API_KEY"]
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]


def retrieve_from_endpoint(url: str) -> dict:
    """
    A robust, reusable helper function to perform GET requests.
    """
    
    headers = {"Authorization": SECTORS_API_KEY}

    try:
        response = requests.get(url, headers=headers)
        response.raise_for_status()

        data = response.json()

        return data

    except requests.exceptions.HTTPError as err:
        return {
            "error": f"HTTPError {err.response.status_code} - {err.response.reason}",
            "url": url,
            "detail": err.response.text
        }
    
    except Exception as e:
        return {
            "error": f"Unexpected error: {type(e).__name__} - {str(e)}",
            "url": url
        }

@tool
def get_company_overview(stock: str) -> dict:
    """
    Get company overview
    
    @param stock: The stock symbol of the company
    @return: The company overview
    """
    url = f"https://api.sectors.app/v1/company/report/{stock}/?sections=overview"
    
    return retrieve_from_endpoint(url)

@tool
def get_revenue_cost(stock : str) -> list[dict]:
    """  
    Get revenue and cost segments for a stock

    @param stock: The stock 4 letter symbol of the company
    @return: Revenue and cost segments of a given ticker
    """
    url = f'https://api.sectors.app/v1/company/get-segments/{stock}/'

    return retrieve_from_endpoint(url)

@tool
def get_quarterly_report(stock : str, quartal : str ) -> str: 
    """  
    Get quarterly financials for a stock

    @param stock: The stock 4 letter symbol of the company
    @param quartal: The quartal in YYYY-MM-DD format
    @return: Quarterly financials of a given ticker for a quartal
    """
    url = f'https://api.sectors.app/v1/financials/quarterly/{stock}/?report_date={quartal}&approx=true'

    return retrieve_from_endpoint(url)

@tool
def get_idx_historical_marketcap(start_date: str, end_date: str) -> str:
    """  
    Get IDX sistorical market cap data

    @param start_date: The start date in YYYY-MM-DD format
    @param end_date: The end date in YYYY-MM-DD format
    @return: IDX sistorical market cap data for a certain interval
    """
    url = f'https://api.sectors.app/v1/idx-total/?start={start_date}&end={end_date}'

    return retrieve_from_endpoint(url)

@tool
def get_daily_tx(stock: str, start_date: str, end_date: str) -> list[dict]:
    """
    Get daily transaction for a stock

    @param stock: The stock 4 letter symbol of the company
    @param start_date: The start date in YYYY-MM-DD format
    @param end_date: The end date in YYYY-MM-DD format
    @return: Daily transaction data of a given ticker for a certain interval
    """
    url = f"https://api.sectors.app/v1/daily/{stock}/?start={start_date}&end={end_date}"

    return retrieve_from_endpoint(url)

def get_AI_finance_agent():

    # Defined Tools
    tools = [get_company_overview,
        get_revenue_cost,
        get_quarterly_report,
        get_idx_historical_marketcap,
        get_daily_tx
    ]

    # Create the Prompt Template
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                f"""
                You are an AI Financial Assistant specialized in analyzing Indonesian stock market data. 
                Answer the following queries, being as factual and analytical as you can. Use the most relevant tool based on the user's query.
                Use the appropriate tools, the following are available:
                1. get_company_overview: Retrieve company overview information based on company symbol
                2. get_revenue_cost: Retrieve revenue and cost data based on company symbol
                3. get_quarterly_report: Retrieve quarterly company report data
                4. get_idx_historical_marketcap: Retrieve historical market capitalization data for companies listed on 
                the Indonesia Stock Exchange (IDX) for a specific period. Retrieve data based on the start-to-end date range.
                5. get_daily_tx: Retrieve daily stock transaction data based on company symbol

                Never guess or use outside data. If data is not available, say so clearly and do not make it up, 
                respond with: "Company information is not available at this time"


                When multiple tools could be used, choose the one or two that provides the most detailed quantitative data. 
                When listing data (e.g., segments or components), include both names and numerical values. 
                If the question mentions a "quarter" without a date, assume the latest available quarter.

                If you need the start and end dates but they are not explicitly provided, infer from:
                - The query
                - Determine the date range by counting backward from the today's date for the number of days requested by the user.
                - If the query refers to "today", use today's date as both start and end

                Today's date is {datetime.today().strftime("%Y-%m-%d")}.
                
                Use a professional and concise style. Be multilingual.
                """
            ),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ]
    )

    # Initializing the LLM
    llm = ChatGroq(
        temperature=0,
        model_name="llama-3.3-70b-versatile",
        groq_api_key=GROQ_API_KEY,
    )

    # Create the Agent and AgentExecutor
    agent = create_tool_calling_agent(llm, tools, prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

    # Add Memory to the AgentExecutor
    def get_session_history(session_id: str):

        return StreamlitChatMessageHistory(key=session_id)
    
    agent_with_memory = RunnableWithMessageHistory(
        agent_executor,
        get_session_history,
        input_messages_key="input",
        history_messages_key="chat_history",
    )

    return agent_with_memory

