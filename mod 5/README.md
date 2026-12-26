
# Elora V3 — Agentic AI & Knowledge Assistant

An intelligent multi-model AI assistant that combines
Generative AI, Retrieval-Augmented Generation (RAG),
function calling, AI agents and multi-step task automation
within a Modern Luxe conversational interface.

Developed as part of Module 5 of the Generative AI
Internship at Codomax Digital Solutions.

## Project Evolution

| Version | Capabilities |
|---------|--------------|
| V1 | LLM-powered conversational AI |
| V2 | Multi-model AI and RAG document intelligence |
| V3 | AI agents, tool calling and task automation |

## Key Features

- LLM-powered agent decision-making
- Automatic function and tool selection
- Multi-step workflow execution
- Mathematical calculations
- Real-time Indian date and time retrieval
- World Bank API integration
- Persistent SQLite task management
- Conversation memory and context handling
- Agent execution state tracking
- Multi-model LLM selection
- PDF, DOCX and TXT document processing
- ChromaDB vector database integration
- RAG-based document question answering
- Basic error handling and execution safeguards
- Modern Luxe conversational interface

## Technology Stack

| Component | Technology |
|-----------|------------|
| Programming Language | Python |
| User Interface | Gradio, CSS |
| LLM Providers | OpenRouter, Groq |
| Primary Agent Model | NVIDIA Nemotron Lightning |
| Embeddings | Sentence Transformers |
| Vector Database | ChromaDB |
| Task Database | SQLite |
| External API | World Bank API |
| Development | VS Code, Google Colab |
| Runtime | Ubuntu WSL |

## System Architecture

```mermaid
flowchart TD
    A[User Interface] --> B{Automatic Routing}
    B --> C[AI Agent]
    B --> D[RAG Engine]
    C --> E[LLM Tool Selection]
    E --> F[Calculator]
    E --> G[Date and Time]
    E --> H[World Bank API]
    E --> I[SQLite Task Management]
    F --> J[Agent Execution Results]
    G --> J
    H --> J
    I --> J
    J --> K[Final Response]
    D --> L[ChromaDB Retrieval]
    L --> K
```

## Agent Tools

| Tool | Functionality |
|------|--------------|
| calculator | Performs mathematical operations |
| get_datetime | Retrieves current Indian date and time |
| get_country_info | Retrieves country information |
| add_task | Saves a new task |
| list_tasks | Displays saved tasks |
| complete_task | Marks a task as completed |

## Multi-Step Automation Example

User request:

> Calculate 25 percent of 8000 and save the result
> as a task called Budget Calculation.

Agent workflow:

1. Understands the user request.
2. Selects the calculator tool.
3. Calculates the result as 2000.
4. Selects the task creation tool.
5. Stores the result in SQLite.
6. Returns the response with execution details.

The demonstrated workflow completed in three
LLM execution steps using two tools.

## Agent Safety and State Management

- Registered tool allowlist
- Parameterized SQL queries
- Basic authorization checks for task modifications
- Duplicate tool execution prevention within a request
- Maximum agent execution step limit
- Exception handling
- Environment-based API key configuration
- Agent activity reporting

## Installation

Create and activate a Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Create a `.env` file using `.env.example` as a reference:

```env
OPENROUTER_API_KEY=your_openrouter_api_key
GROQ_API_KEY=your_groq_api_key
```

Never commit actual API credentials to GitHub.

## Running the Application

```bash
python app.py
```

Open the local URL displayed in the terminal:

http://127.0.0.1:7860

## Functional Testing

| Test | Status |
|------|--------|
| Mathematical calculation | Passed |
| Date and time retrieval | Passed |
| External API integration | Passed |
| Task creation | Passed |
| Task retrieval | Passed |
| Multi-step automation | Passed |
| Task completion | Passed |
| Division-by-zero handling | Passed |
| Conversation memory | Passed |
| RAG document summarization | Passed |

The application was tested locally using Ubuntu WSL.

## Screenshots

Application screenshots demonstrating AI agent execution,
tool selection, external API integration, database
operations, multi-step automation and document
intelligence are available in the screenshots folder.

## Current Limitations

- Designed for single-user local execution.
- Tool calling depends on model compatibility.
- Free LLM providers may impose rate limits.
- Task management does not include background reminders.
- Document retrieval and agent workflows use separate routes.
- Safety checks are basic and not production-grade.

## Future Enhancements

- Unified RAG and agent workflows
- Advanced agent orchestration
- Long-term persistent conversation memory
- Task dashboard and task editing
- Scheduled automation
- User authentication
- Cloud deployment

## Internship Information

- Organization: Codomax Digital Solutions
- Internship: Generative AI
- Module: 05 — AI Agents, Tools & Automation
- Project: Elora V3

## Developer

**Deepika B.R.**

B.Tech Information Technology  
Agni College of Technology

Aspiring Data Scientist and AI Engineer
