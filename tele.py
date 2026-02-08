import os
import sqlite3
from dotenv import load_dotenv
from typing import TypedDict, Annotated, List
from langchain_openai.chat_models import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import BaseMessage, add_messages
from telegram import Update
from telegram.ext import ApplicationBuilder, MessageHandler, filters, ContextTypes

import http.server
import socketserver
import threading

def run_dummy_server():
    handler = http.server.SimpleHTTPRequestHandler
    with socketserver.TCPServer(("", 10000), handler) as httpd:
        httpd.serve_forever()

# બોટ શરૂ કરતા પહેલા આ સર્વર રન કરો
threading.Thread(target=run_dummy_server, daemon=True).start()

load_dotenv()

# --- LangGraph Setup ---
conn = sqlite3.connect(database='chat_bot.db', check_same_thread=False)
checkpointer = SqliteSaver(conn=conn)

class ChatState(TypedDict):
    messages: Annotated[List[BaseMessage], add_messages]

def question_answer(state: ChatState):
    model = ChatOpenAI(model='gpt-4o-mini')
    # LangGraph માં આપણે આખું લિસ્ટ મોકલીએ છીએ જેથી મેમરી જળવાય
    response = model.invoke(state['messages'])
    return {'messages': [response]}

graph = StateGraph(ChatState)
graph.add_node('question_answer', question_answer)
graph.add_edge(START, 'question_answer')
graph.add_edge('question_answer', END)
workflow = graph.compile(checkpointer=checkpointer)

# --- Telegram Logic ---
async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_text = update.message.text
    # દરેક યુઝર માટે અલગ thread_id વાપરવો જેથી મેમરી મિક્સ ન થાય
    config = {'configurable': {'thread_id': str(update.message.chat_id)}}
    
    # LangGraph રન કરો
    result = workflow.invoke({'messages': [user_text]}, config=config)
    
    # છેલ્લો જવાબ મેળવો
    bot_response = result['messages'][-1].content
    
    # Telegram માં જવાબ મોકલો
    await update.message.reply_text(bot_response)

if __name__ == '__main__':
    # તમારો Telegram Token અહીં મૂકો
    token = os.getenv('TELEGRAM_BOT_TOKEN')
    
    app = ApplicationBuilder().token(token).build()
    app.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), handle_message))
    
    print("Bot is running...")
    app.run_polling()