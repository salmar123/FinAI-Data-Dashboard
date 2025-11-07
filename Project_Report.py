## --- Import Library --- ##
import streamlit as st

import pandas as pd
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv()

from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent

from tools import get_AI_finance_agent
from langchain_community.chat_message_histories import StreamlitChatMessageHistory
from datetime import datetime

## --- Inisialisasi LLM Groq --- ##
MODEL = "llama-3.3-70b-versatile"
llm = ChatGroq(model=MODEL, temperature=0.0)

## --- Load Data --- ##
filepath = "data_input_dashboard/Finance_Trends.csv"
df = pd.read_csv(filepath)

## --- Create Pandas DataFrame Agent --- ##
agent_df = create_pandas_dataframe_agent(llm = llm,
                                         df = df,
                                         verbose = False,
                                         allow_dangerous_code=True,
                                         )

## --- Application Title --- ##
st.set_page_config(
    page_title="FinAI Data Dashboard",
    page_icon="🪄",
    layout="wide"
)
 
st.sidebar.title("🪄 FinAI Data Dashboard")
st.sidebar.caption("Static AI and Chatbot AI to Data Finance")

## --- Sidebar --- ##

st.sidebar.markdown("## 👇 Page Section")

page = st.sidebar.radio(
    "Move to:",
    ["ℹ️ About Dashboard",
     "📈 AI Data Analysis", 
     "🗨️ Assistant Data Chatbot"]
)

st.sidebar.markdown("## ✨ Chatbot")

if "selectbox_selection" not in st.session_state:
    st.session_state['selectbox_selection'] = ["First Chat"]

selectbox_selection = st.session_state['selectbox_selection']

if st.sidebar.button("✍️ New Chat Here", use_container_width=True, help="start a new chat"):
    selectbox_selection.append(f"New Chat - {datetime.now().strftime('%H:%M:%S')}")

session_id = st.sidebar.selectbox("History Chats", options=selectbox_selection, index=len(selectbox_selection)-1)

## -- Page -- ##
if page == "ℹ️ About Dashboard":
    st.subheader("Get to Know This FinAI Data Dashboard")
    st.markdown("ℹ️ **About**")
    multi = '''
    Provide data using AI Data Analysis with CSV Agent and Assistant Data Chatbot with LLM and RAG Agents. This dashboard helps you get data analysis, accurate data and answers to your financial data questions. 
    In AI Data Analysis, simply click a button to view summaries and data visualizations.
    In Assistant Data Chatbot, simply type your question, and the chatbot will respond and help you get data in real time.

    💡 **Features of AI Data Analysis** 💡
    
    Provides specific data that can be analyzed with AI summaries and automatic data visualization creation.

    💡 **Features of Assistant Data Chatbot** 💡
                        
    - 🏦 Company Overview
                        
        Gives information about any company, including sector, market cap, financial metrics, and other facts.
                                        
    - 💸 Company Revenue and Cost Segments 
                        
        Provides data on the company sources of income and the main types of costs incurred to generate that income.
    
    - 📑 Company Quarterly Financials
                        
        Gives data of quarterly financial reports of a company, including cash flow, deposit, and other financial sectors.

    - 📶 Company IDX Historical Market Cap Data
                        
        Display a data of total market capitalization value of companies listed on the Indonesia Stock Exchange (IDX).

    - 🗓️ Daily Transactions Data
                        
        Provides a day-by-day breakdown of total transactions.

    🔗🌐 Citations: Financial AI Algoritma Academy and Kaggle (lisense: [CCO:Public Domain](https://creativecommons.org/publicdomain/zero/1.0/))
        '''
    st.markdown(multi)

if page == "📈 AI Data Analysis":
    st.subheader("AI Data Analysis: Finance Trends")
    st.info('Data source of Finance Trends: [Kaggle Datasets](https://www.kaggle.com/datasets/ayeshasiddiqa123/finance-trends-2020-2025/data)', icon="📌")
    with st.container(border=False):

        ## -- Tabs untuk 2 jenis analisis
        tab1, tab2= st.tabs(["💰 Investment Preference Score", "👨🏻‍💼 Investor Return Expectations",])

        ## -- Tab 1: Investment Preference Score
        with tab1:
            st.subheader("Insight 1: Investment Preference Score")
            if st.button("Show Result 1 Here"):
                # 💰 Investment Preference Score
                response1 = agent_df.invoke("Analyze the average investment preference scores between Equity_Market and Gold. Calculate and summarize the mean, median, and standard deviation. Give the summary.", handle_parsing_errors=True)
                st.write(response1['output'])
        

        ## -- Tab 2: Investor Return Expectations
        with tab2:
            st.subheader("Insight 2: Investor Return Expectations")
            if st.button("Show Result 2 Here"):
                # 💼 Financial Incentives
                response3 = agent_df.invoke("Analyze how investor's expected returns Expect vary across different investor profile attributes such as Age_Group and Gender", handle_parsing_errors=True)
                st.write(response3['output'])
     

if page == "🗨️ Assistant Data Chatbot":
    st.subheader("Assistant Data Chatbot")

    ## -- Displaying Chat History
    chat_history = StreamlitChatMessageHistory(key=session_id)

    for message in chat_history.messages:
        with st.chat_message(message.type):
            st.markdown(message.content)
            
    ## -- Chat Interface
    prompt = st.chat_input("Ask the chatbot about finance!")
    agent = get_AI_finance_agent()
    if prompt:
        with st.chat_message("human"):
            st.markdown(prompt)

        with st.chat_message("ai"):
            response = agent.invoke({"input": prompt},
                                    config={"configurable": {"session_id": session_id}})
            st.markdown(response['output'])
