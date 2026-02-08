from langchain_openai.chat_models import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from typing import TypedDict,Annotated,List
from langgraph.graph import StateGraph,START,END
from langgraph.graph.message import BaseMessage,add_messages
from dotenv import load_dotenv
import os
import sqlite3

load_dotenv()
conn=sqlite3.connect(database='chat_bot.db',check_same_thread=False)
checkpointer=SqliteSaver(conn=conn)
config={'configurable':{'thread_id':'th_1'}}

class chat_bot(TypedDict):
    messages:Annotated[List[BaseMessage],add_messages]

def question_answer(state:chat_bot):
    question=state['messages']
    model=ChatOpenAI(api_key=os.getenv('OPENAI_API_KEY'),model='gpt-4o-mini')
    response=model.invoke(f"give me answer of this question : {question}").content
    return {'messages':[response]}

graph=StateGraph(chat_bot)

graph.add_node('question_answer',question_answer)

graph.add_edge(START,'question_answer')
graph.add_edge('question_answer',END)

wrokflow=graph.compile(checkpointer=checkpointer)

while True:
    question=input("Enter your question: ")
    print(f"user --> {question}")

    if question.strip().lower() in ['exit','quit']:
        print("Exiting the chat bot. Goodbye!")
        break

    response=wrokflow.invoke({'messages':[question]},config=config)
    print(f"chat_bot --> {response['messages'][-1].content}")