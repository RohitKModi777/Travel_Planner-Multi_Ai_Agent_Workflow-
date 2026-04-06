# ✈️ Travel Planner — Multi-Agent AI Workflow

A multi-agent AI system built with **LangChain**, **LangGraph**, and **Groq API** that generates a complete travel plan through 4 specialized agents, visualized via a **Streamlit** web UI.

---

## 🤖 Agent Pipeline

```
User Input
    │
    ▼
🔍 Research Agent     →  Destination overview, visa info, travel tips
    │
    ▼
🗓️ Itinerary Agent    →  Day-by-day activity plan
    │
    ▼
💰 Budget Agent       →  Cost breakdown per category
    │
    ▼
📋 Summary Agent      →  Final compiled travel plan
```

All agents share a common `TravelState` and are orchestrated as a sequential LangGraph pipeline.

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| LangChain | LLM interaction & prompt management |
| LangGraph | Agent workflow orchestration |
| Groq API | Fast LLM inference (`openai/gpt-oss-20b`) |
| Streamlit | Interactive web UI |
| python-dotenv | Environment variable management |

---

## 🚀 Getting Started

### 1. Clone the repo

```bash
git clone https://github.com/RohitKModi777/Travel_Planner-Multi_Ai_Agent_Workflow-.git
cd Travel_Planner-Multi_Ai_Agent_Workflow-
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set up environment variables

Create a `.env` file in the root directory:

```env
GROQ_API_KEY="your_groq_api_key_here"
```

### 4. Run the app

```bash
streamlit run travel_planner.py
```

---

## 💡 Example Input

| Field | Example Value |
|-------|--------------|
| Destination | Bali, Indonesia |
| Duration | 7 days |
| Total Budget | $1500 |
| Preferences | beach, culture, food |

---

## 📁 Project Structure

```
├── travel_planner.py     # Main application (all agents + UI)
├── requirements.txt      # Python dependencies
├── .env                  # API keys (not committed)
├── .gitignore            # Git ignore rules
└── README.md             # Project documentation
```

---

## 🧠 How It Works

1. User fills in trip details in the sidebar
2. LangGraph compiles a 4-node sequential graph
3. Each agent node calls the Groq LLM with a role-specific system prompt
4. State is passed between agents via a shared `TypedDict`
5. Results are displayed in 4 tabs: Final Plan, Research, Itinerary, Budget

---

## 📦 Dependencies

```
langchain
langchain-groq
langgraph
python-dotenv
streamlit
```

---

## 👨‍💻 Author

**Rohit K Modi**  
Multi-Agent AI Systems Assignment — LangChain + LangGraph
