import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

load_dotenv()

GROQ_API_KEY=os.getenv("GROQ_API_KEY")
model = ChatGroq(model="llama-3.1-8b-instant", api_key=GROQ_API_KEY, temperature=0.2)

class Blogstate(TypedDict):
    title: str
    outline: str
    content: str

def create_outline(state:Blogstate)-> Blogstate:
    title=state['title']
    prompt=f'Generate a detailed outline on blog on topic: {title}'
    outline=model.invoke(prompt).content
    state['outline']=outline
    return state

def create_blog(state:Blogstate)-> Blogstate:
    title=state['title']
    outline=state['outline']
    prompt=f'Write a detailed outline on blog on title: {title} using following outline: {outline}'
    content=model.invoke(prompt).content
    state['content']=content
    return state

#Create a graph
graph=StateGraph(Blogstate)

#Nodes
graph.add_node('create_outline',create_outline)
graph.add_node('create_blog',create_blog)

#edges
graph.add_edge(START,'create_outline')
graph.add_edge('create_outline','create_blog')
graph.add_edge('create_blog',END)

#compile
workflow = graph.compile()
initial_state={'title':'Current hot topic in AI'}

if __name__=='__main__':
    final_state=workflow.invoke(initial_state)
    print(final_state['outline'])
    print(final_state['content'])

