import os
from typing import TypedDict
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
MODEL_NAME = "openai/gpt-oss-20b"


class TravelState(TypedDict):
    destination: str
    duration: str
    budget: str
    preferences: str
    research_output: str
    itinerary_output: str
    budget_output: str
    final_plan: str


def get_llm() -> ChatGroq:
    return ChatGroq(api_key=GROQ_API_KEY, model=MODEL_NAME, temperature=0.7)


def research_agent(state: TravelState) -> TravelState:
    llm = get_llm()
    response = llm.invoke([
        SystemMessage(content=(
            "You are an expert travel researcher. Provide concise, accurate info about a destination. "
            "Cover: overview, best time to visit, travel tips, visa requirements, culture, language, currency."
        )),
        HumanMessage(content=(
            f"Destination: {state['destination']}\n"
            f"Trip Duration: {state['duration']}\n"
            f"Preferences: {state['preferences']}\n\n"
            "Provide a well-structured destination research summary."
        )),
    ])
    return {**state, "research_output": response.content}


def itinerary_agent(state: TravelState) -> TravelState:
    llm = get_llm()
    response = llm.invoke([
        SystemMessage(content=(
            "You are an expert travel itinerary planner. Create a detailed, realistic day-by-day itinerary. "
            "Include morning, afternoon, and evening activities with specific places and experiences."
        )),
        HumanMessage(content=(
            f"Destination: {state['destination']}\n"
            f"Trip Duration: {state['duration']}\n"
            f"Preferences: {state['preferences']}\n\n"
            f"Destination Research:\n{state['research_output']}\n\n"
            "Create a detailed day-by-day itinerary."
        )),
    ])
    return {**state, "itinerary_output": response.content}


def budget_agent(state: TravelState) -> TravelState:
    llm = get_llm()
    response = llm.invoke([
        SystemMessage(content=(
            "You are an expert travel budget planner. Provide a realistic cost breakdown. "
            "Cover: flights, accommodation, food, transport, activities, shopping, miscellaneous. "
            "Give estimated costs per category, a total, and money-saving tips."
        )),
        HumanMessage(content=(
            f"Destination: {state['destination']}\n"
            f"Trip Duration: {state['duration']}\n"
            f"Total Budget: {state['budget']}\n"
            f"Preferences: {state['preferences']}\n\n"
            f"Planned Itinerary:\n{state['itinerary_output']}\n\n"
            "Provide a detailed budget breakdown."
        )),
    ])
    return {**state, "budget_output": response.content}


def summary_agent(state: TravelState) -> TravelState:
    llm = get_llm()
    response = llm.invoke([
        SystemMessage(content=(
            "You are a professional travel consultant. Compile all research, itinerary, and budget info "
            "into a single polished, easy-to-read travel plan with clear sections."
        )),
        HumanMessage(content=(
            f"Destination: {state['destination']}\n"
            f"Duration: {state['duration']}\n"
            f"Budget: {state['budget']}\n"
            f"Preferences: {state['preferences']}\n\n"
            f"=== DESTINATION RESEARCH ===\n{state['research_output']}\n\n"
            f"=== ITINERARY ===\n{state['itinerary_output']}\n\n"
            f"=== BUDGET BREAKDOWN ===\n{state['budget_output']}\n\n"
            "Compile everything into one final, well-formatted travel plan."
        )),
    ])
    return {**state, "final_plan": response.content}


def build_graph():
    graph = StateGraph(TravelState)
    graph.add_node("research_agent", research_agent)
    graph.add_node("itinerary_agent", itinerary_agent)
    graph.add_node("budget_agent", budget_agent)
    graph.add_node("summary_agent", summary_agent)
    graph.set_entry_point("research_agent")
    graph.add_edge("research_agent", "itinerary_agent")
    graph.add_edge("itinerary_agent", "budget_agent")
    graph.add_edge("budget_agent", "summary_agent")
    graph.add_edge("summary_agent", END)
    return graph.compile()


def run_ui():
    st.set_page_config(page_title="AI Travel Planner", page_icon="✈️", layout="wide")

    st.title("✈️ AI Travel Planner")
    st.caption("Multi-Agent System powered by LangChain · LangGraph · Groq")

    with st.sidebar:
        st.header("🗺️ Trip Details")
        destination = st.text_input("Destination", placeholder="e.g. Tokyo, Japan")
        duration    = st.text_input("Duration", placeholder="e.g. 7 days", value="7 days")
        budget      = st.text_input("Total Budget", placeholder="e.g. $2000", value="$2000")
        preferences = st.text_input("Preferences", placeholder="e.g. adventure, food, culture")
        generate    = st.button("Generate Travel Plan", type="primary", use_container_width=True)

        st.divider()
        st.markdown("**Agent Pipeline**")
        st.markdown("1. 🔍 Research Agent")
        st.markdown("2. 🗓️ Itinerary Agent")
        st.markdown("3. 💰 Budget Agent")
        st.markdown("4. 📋 Summary Agent")

    if generate:
        if not destination.strip():
            st.error("Please enter a destination.")
            st.stop()

        initial_state: TravelState = {
            "destination":      destination.strip(),
            "duration":         duration.strip() or "7 days",
            "budget":           budget.strip() or "$2000",
            "preferences":      preferences.strip() or "general sightseeing",
            "research_output":  "",
            "itinerary_output": "",
            "budget_output":    "",
            "final_plan":       "",
        }

        app = build_graph()

        col1, col2 = st.columns([3, 1])
        with col2:
            status = st.status("Running agents...", expanded=True)

        with status:
            st.write("🔍 Research Agent running...")
            state = research_agent(initial_state)

            st.write("🗓️ Itinerary Agent running...")
            state = itinerary_agent(state)

            st.write("💰 Budget Agent running...")
            state = budget_agent(state)

            st.write("📋 Summary Agent running...")
            state = summary_agent(state)

            status.update(label="All agents complete!", state="complete")

        tab1, tab2, tab3, tab4 = st.tabs([
            "📋 Final Plan", "🔍 Research", "🗓️ Itinerary", "💰 Budget"
        ])

        with tab1:
            st.subheader(f"Your Travel Plan — {destination}")
            st.markdown(state["final_plan"])

        with tab2:
            st.subheader("Destination Research")
            st.markdown(state["research_output"])

        with tab3:
            st.subheader("Day-by-Day Itinerary")
            st.markdown(state["itinerary_output"])

        with tab4:
            st.subheader("Budget Breakdown")
            st.markdown(state["budget_output"])


def main():
    run_ui()


if __name__ == "__main__":
    main()
