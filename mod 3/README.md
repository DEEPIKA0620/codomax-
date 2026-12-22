# ✦ Elora — Your Personal AI Space

### A little space for big ideas.

Elora is an intelligent conversational AI application that combines powerful Large Language Models with an elegant, user-friendly interface. Designed with a Modern Luxe aesthetic, Elora provides a personalised environment for learning, coding, writing, brainstorming and everyday assistance.

Developed as part of **Module 3 — LLM APIs & Application Development** of the Generative AI Internship at **Codomax Digital Solutions**.

## Features

- **Intelligent Conversations:** Real-time AI responses powered by Groq.
- **Conversation Memory:** Context-aware responses using previous messages.
- **Multiple Conversations:** Create and revisit individual chat sessions.
- **Conversation Search:** Quickly locate previous conversations.
- **Custom Instructions:** Personalise the assistant's response behaviour.
- **Suggested Prompts:** Interactive shortcuts for learning, writing, coding and brainstorming.
- **Modern Luxe Interface:** A sophisticated burgundy, blush beige and ivory design.
- **Markdown Support:** Formatted responses, tables and code blocks.
- **Token Monitoring:** Track API token consumption.
- **Error Handling:** Graceful handling of API request failures.
- **Secure Authentication:** API credentials managed through environment variables.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application logic and backend |
| Groq API | LLM inference |
| GPT-OSS 120B | Language model |
| Gradio 6 | Interactive web interface |
| HTML | Interface structure |
| CSS | Custom styling and responsive layout |
| JSON | Structured AI responses |
| Google Colab | Development and experimentation |
| Git & GitHub | Version control |

## Application Architecture

```text
User
  |
  v
Elora User Interface
  |
  v
Python Application
  |
  +-- Conversation Management
  +-- Custom Instructions
  +-- Error Handling
  |
  v
Groq API
  |
  v
GPT-OSS 120B
  |
  v
AI Response + Token Usage
  |
  v
Elora Chat Interface
```

## Application Screenshots

### Welcome Screen

![Elora Welcome Screen](screenshots/welcome_screen.png)

### Conversation Interface

![Elora Chat Interface](screenshots/chat_interface.png)

### Personalised Settings

![Elora Settings](screenshots/settings.png)

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/DEEPIKA0620/Codomax-GenAI-Internship.git
cd "Codomax-GenAI-Internship/mod 3"
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure the Groq API key

Create an API key through the Groq Console:

https://console.groq.com/

Set the API key as an environment variable.

For Windows PowerShell:

```powershell
$env:GROQ_API_KEY="your_api_key"
```

For Linux or macOS:

```bash
export GROQ_API_KEY="your_api_key"
```

Never expose API credentials in source code or public repositories.

### 4. Run the application

```bash
python app.py
```

Open the local URL displayed in the terminal.

## Learning Outcomes

Through this module, the following Generative AI concepts were explored and implemented:

- LLM APIs and authentication
- Secure API key management
- System, user and assistant message roles
- Conversation history and contextual memory
- Model parameters and temperature
- Token usage and API cost management
- Structured JSON response generation
- Exception handling
- Interactive AI application development
- Custom user interface design

## Project Structure

```text
mod 3/
├── Codomax_Module_3_Elora.ipynb
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── screenshots/
    ├── welcome_screen.png
    ├── chat_interface.png
    └── settings.png
```

## Development Roadmap

| Version | Development Focus | Status |
|---|---|---|
| V1 | LLM-powered conversational assistant | Completed |
| V2 | RAG, document processing and vector databases | Planned |
| V3 | AI agents, tool calling and automation | Planned |
| V4 | Integrated GenAI capstone platform | Planned |

## Current Limitations

- Conversation history is maintained within the active application session.
- AI responses depend on API availability and provider rate limits.
- Persistent storage, document retrieval and agentic capabilities are planned for future versions.

## Live Demo

Deployment in progress.

## Developer

**Deepika B.R.**

B.Tech — Information Technology

- GitHub: https://github.com/DEEPIKA0620
- LinkedIn: https://www.linkedin.com/in/deepika-b-r-9b2207329/

## Acknowledgement

Developed as part of the Generative AI Internship at Codomax Digital Solutions, with a focus on practical learning, LLM integration and real-world AI application development.

---

*Elora — Where curiosity meets intelligence.*