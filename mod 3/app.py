
import os
import gradio as gr
from groq import Groq
import uuid

# ==========================================
# 1. API CONFIGURATION
# ==========================================
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise RuntimeError("GROQ_API_KEY is not configured.")

client = Groq(api_key=api_key)

MODEL = "openai/gpt-oss-120b"

DEFAULT_INSTRUCTIONS = """
You are Elora, an intelligent, friendly and helpful
AI assistant. Provide accurate, clear and well-structured
answers. Use Markdown when appropriate.
"""

# ==========================================
# 2. CONVERSATION MANAGEMENT
# ==========================================

def new_chat(chats):
    chats = dict(chats or {})
    chat_id = str(uuid.uuid4())
    chats[chat_id] = {
        "title": "New conversation",
        "messages": []
    }
    return chats, chat_id


def chat_choices(chats, search=""):
    return [
        (chat["title"], chat_id)
        for chat_id, chat in reversed(list(chats.items()))
        if search.lower() in chat["title"].lower()
    ]


def start_chat(chats):
    chats, chat_id = new_chat(chats)

    return (
        chats,
        chat_id,
        [],
        gr.update(choices=chat_choices(chats), value=chat_id),
        gr.update(visible=True),
        gr.update(visible=False),
        "",
        ""
    )


def load_chat(chat_id, chats):
    history = chats.get(chat_id, {}).get("messages", [])

    return (
        chat_id,
        history,
        gr.update(visible=not bool(history)),
        gr.update(visible=bool(history)),
        ""
    )


def search_chats(search, chats):
    return gr.update(choices=chat_choices(chats, search))


# ==========================================
# 3. AI RESPONSE GENERATION
# ==========================================

def send_message(message, chats, chat_id, instructions):

    chats = dict(chats or {})
    message = (message or "").strip()

    if not message:
        history = chats.get(chat_id, {}).get("messages", [])
        return (
            chats, chat_id, history, gr.update(),
            gr.update(), gr.update(), "", ""
        )

    if not chat_id or chat_id not in chats:
        chats, chat_id = new_chat(chats)

    chat = chats[chat_id]
    history = list(chat["messages"])

    if not history:
        chat["title"] = message[:35]

    history.append({
        "role": "user",
        "content": message
    })

    system_prompt = DEFAULT_INSTRUCTIONS

    if instructions:
        system_prompt += "\nUser preferences:\n" + instructions

    api_messages = [
        {"role": "system", "content": system_prompt}
    ] + history[-20:]

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=api_messages,
            temperature=0.7,
            max_tokens=2048
        )

        reply = response.choices[0].message.content

        if not reply:
            reply = "Please try again with a shorter request."

        status = f"Tokens used: {response.usage.total_tokens}"

        if response.choices[0].finish_reason == "length":
            status += " | Response reached token limit."

    except Exception as error:
        reply = (
            "I'm having trouble connecting right now. "
            "Please try again in a moment."
        )
        status = "API request failed."
        print(type(error).__name__)

    history.append({
        "role": "assistant",
        "content": reply
    })

    chat["messages"] = history
    chats[chat_id] = chat

    return (
        chats,
        chat_id,
        history,
        gr.update(
            choices=chat_choices(chats),
            value=chat_id
        ),
        gr.update(visible=False),
        gr.update(visible=True),
        "",
        status
    )


# ==========================================
# 4. SETTINGS
# ==========================================

def save_instructions(instructions):
    return instructions, "Your preferences have been saved."


def reset_instructions():
    return "", "", "Preferences reset successfully."


def clear_chat(chats, chat_id):
    if chat_id in chats:
        chats[chat_id]["messages"] = []
        chats[chat_id]["title"] = "New conversation"

    return (
        chats,
        [],
        gr.update(choices=chat_choices(chats), value=chat_id),
        gr.update(visible=True),
        gr.update(visible=False),
        ""
    )


# ==========================================
# 5. MODERN LUXE CSS
# ==========================================

custom_css = """

:root {
    --wine: #722F43;
    --ivory: #FFFDF9;
    --blush: #F4EAE4;
    --rose: #E7C9C8;
    --muted: #947C7D;
}

body, .gradio-container {
    background: #FFFDF9 !important;
    color: #382B2D !important;
    font-family: 'Inter', Arial, sans-serif !important;
}

.gradio-container {
    width: 100% !important;
    max-width: none !important;
    padding: 0 !important;
    margin: 0 !important;
}

#app-layout {
    gap: 0 !important;
    min-height: 92vh;
}

/* Sidebar */

#sidebar {
    background: #F4EAE4 !important;
    padding: 25px 18px !important;
    border-right: 1px solid #E7C9C8 !important;
    min-height: 92vh;
}

#brand {
    font-family: Georgia, serif;
    font-size: 38px;
    font-weight: bold;
    color: #722F43;
    letter-spacing: 1px;
}

#tagline {
    font-size: 10px;
    color: #947C7D;
    letter-spacing: 2px;
    margin-bottom: 24px;
}

#sidebar button {
    background: transparent !important;
    color: #722F43 !important;
    border: 1px solid transparent !important;
    border-radius: 10px !important;
    font-weight: 500 !important;
    box-shadow: none !important;
}

#sidebar button:hover {
    background: #E7C9C8 !important;
}

#new-chat button, button#new-chat {
    background: #722F43 !important;
    color: #FFFDF9 !important;
    border-radius: 12px !important;
    min-height: 44px;
}

/* Main workspace */

#main-panel {
    background: #FFFDF9 !important;
    padding: 20px 35px !important;
    min-height: 92vh;
}

#topbar {
    color: #722F43;
    padding: 10px 0;
    border-bottom: 1px solid #EADBD6;
    font-size: 16px;
    font-weight: 600;
}

/* Welcome screen */

#welcome {
    text-align: center !important;
    padding: 65px 10px 25px;
}

#welcome .symbol {
    font-size: 45px;
    color: #722F43;
}

#welcome .eyebrow {
    color: #947C7D;
    letter-spacing: 3px;
    font-size: 11px;
}

#welcome h1 {
    font-family: Georgia, serif !important;
    color: #722F43 !important;
    font-size: clamp(26px, 3vw, 43px) !important;
    font-weight: 500 !important;
    margin: 15px 0 !important;
}

#welcome p {
    color: #947C7D !important;
    font-size: 14px;
}

#welcome-panel {
    max-width: 780px;
    width: 100%;
    margin: auto !important;
}

/* Prompt cards */

.prompt-button {
    background: #F8F0EC !important;
    color: #722F43 !important;
    border: 1px solid #E7C9C8 !important;
    border-radius: 16px !important;
    min-height: 65px !important;
    font-weight: 500 !important;
    transition: all 0.2s ease;
}

.prompt-button:hover {
    background: #E7C9C8 !important;
    transform: translateY(-2px);
}

/* Chat window */

#chat-window {
    border: none !important;
    background: #FFFDF9 !important;
    box-shadow: none !important;
    max-width: 950px;
    margin: auto !important;
}

#chat-window .message.user {
    background: #F4EAE4 !important;
    color: #382B2D !important;
    border-radius: 18px !important;
}

#chat-window .message.bot {
    background: transparent !important;
    color: #382B2D !important;
}

/* Message composer */

#composer {
    background: white !important;
    border: 1px solid #D9BABB !important;
    border-radius: 22px !important;
    padding: 12px !important;
    max-width: 850px;
    width: 100%;
    margin: 20px auto 0 !important;
    box-shadow: 0 4px 20px rgba(114,47,67,0.05);
}

#message-input textarea {
    background: white !important;
    border: none !important;
    color: #382B2D !important;
    box-shadow: none !important;
    font-size: 15px !important;
}

#send-button {
    background: #722F43 !important;
    color: white !important;
    border-radius: 50% !important;
    min-width: 44px !important;
    max-width: 44px !important;
    height: 44px !important;
    border: none !important;
}

#disclaimer {
    text-align: center;
    color: #947C7D;
    font-size: 11px;
    margin-top: 10px;
}

footer {
    display: none !important;
}

@media(max-width: 700px) {
    #sidebar {
        min-height: auto;
    }

    #main-panel {
        padding: 15px !important;
    }

    #welcome {
        padding-top: 25px;
    }
}

/* FINAL ELORA UI REFINEMENTS */

/* Full-screen workspace */

html, body {
    height: 100% !important;
    overflow: hidden !important;
    margin: 0 !important;
}

.gradio-container {
    height: 100dvh !important;
    padding: 0 !important;
    overflow: hidden !important;
}

#app-layout {
    height: 100dvh !important;
    min-height: 0 !important;
    overflow: hidden !important;
    align-items: stretch !important;
}

/* Fixed sidebar */

#sidebar {
    height: 100dvh !important;
    min-height: 0 !important;
    overflow-y: auto !important;
    flex: 0 0 260px !important;
    box-sizing: border-box !important;
    scrollbar-width: thin;
}

/* Remove default sidebar containers */

#sidebar .block,
#sidebar .form,
#sidebar .wrap,
#sidebar .accordion {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

#sidebar input,
#sidebar textarea {
    background: #F8F0EC !important;
    color: #722F43 !important;
    border: 1px solid #E7C9C8 !important;
    border-radius: 10px !important;
    box-shadow: none !important;
}

/* ChatGPT-style recent chat titles */

#recent-chat-list {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    box-shadow: none !important;
}

#recent-chat-list .wrap {
    display: flex !important;
    flex-direction: column !important;
    gap: 4px !important;
}

#recent-chat-list label {
    display: flex !important;
    width: 100% !important;
    background: transparent !important;
    color: #722F43 !important;
    border: none !important;
    border-radius: 9px !important;
    padding: 11px 12px !important;
    cursor: pointer !important;
    box-sizing: border-box !important;
    font-size: 13px !important;
    transition: background 0.2s ease;
}

#recent-chat-list input[type="radio"] {
    position: absolute !important;
    opacity: 0 !important;
    width: 1px !important;
    height: 1px !important;
}

#recent-chat-list label:hover {
    background: #EEDDD8 !important;
}

#recent-chat-list label:has(input:checked) {
    background: #E7C9C8 !important;
    font-weight: 600 !important;
}

#recent-chat-list label:focus-within {
    outline: 2px solid #722F43 !important;
}

/* Main workspace */

#main-panel {
    height: 100dvh !important;
    min-height: 0 !important;
    min-width: 0 !important;
    display: flex !important;
    flex-direction: column !important;
    overflow: hidden !important;
    box-sizing: border-box !important;
    padding: 18px 35px !important;
}

#topbar {
    flex-shrink: 0 !important;
}

/* Center the welcome screen */

#welcome-panel {
    flex: 1 1 auto !important;
    min-height: 0 !important;
    overflow-y: auto !important;
    justify-content: center !important;
}

#welcome {
    padding: 20px 10px !important;
}

/* Scroll only the conversation area */

#chat-window {
    flex: 1 1 0 !important;
    min-height: 0 !important;
    height: auto !important;
    width: 100% !important;
    overflow-y: auto !important;
    scrollbar-width: thin;
    scrollbar-color: #D9BABB transparent;
}

/* Keep message composer at bottom */

#composer {
    flex-shrink: 0 !important;
    margin: auto auto 0 !important;
    width: 100% !important;
    max-width: 850px !important;
    box-sizing: border-box !important;
}

#disclaimer {
    flex-shrink: 0 !important;
    margin: 4px 0 !important;
}

/* Match Gradio accent colors */

.gradio-container {
    --color-accent: #722F43 !important;
    --color-accent-soft: #F4EAE4 !important;
}

/* Mobile fallback */

@media(max-width: 700px) {
    html, body {
        overflow: auto !important;
    }

    .gradio-container,
    #app-layout {
        height: auto !important;
        overflow: visible !important;
    }

    #sidebar {
        height: auto !important;
        flex: 1 1 100% !important;
    }

    #main-panel {
        height: 90dvh !important;
        padding: 15px !important;
    }
}

/* FIX SIDEBAR SETTINGS OVERFLOW */

#sidebar {
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
    align-items: stretch !important;
    width: 260px !important;
    min-width: 260px !important;
    max-width: 260px !important;
    overflow-x: hidden !important;
    overflow-y: auto !important;
}

#sidebar > * {
    flex-shrink: 0 !important;
    width: 100% !important;
    min-width: 0 !important;
    max-width: 100% !important;
    box-sizing: border-box !important;
}

#sidebar .accordion,
#sidebar .block,
#sidebar .form,
#sidebar .wrap {
    min-width: 0 !important;
    max-width: 100% !important;
    box-sizing: border-box !important;
}

#sidebar textarea,
#sidebar input,
#sidebar button {
    min-width: 0 !important;
    max-width: 100% !important;
    box-sizing: border-box !important;
}

#sidebar textarea {
    width: 100% !important;
    resize: vertical !important;
}

@media(max-width: 700px) {
    #sidebar {
        width: 100% !important;
        min-width: 0 !important;
        max-width: 100% !important;
    }
}

"""

# ==========================================
# 6. USER INTERFACE
# ==========================================

with gr.Blocks(
    title="Elora | Personal AI Space",
    fill_width=True
) as elora:

    chats_state = gr.State({})
    active_chat = gr.State(None)
    saved_instructions = gr.State("")

    with gr.Row(
        equal_height=False,
        elem_id="app-layout"
    ):

        # LEFT SIDEBAR

        with gr.Column(
            scale=1,
            min_width=240,
            elem_id="sidebar"
        ):

            gr.HTML("""
                <div id="brand">elora.</div>
                <div id="tagline">
                    YOUR PERSONAL AI SPACE
                </div>
            """)

            new_button = gr.Button(
                "+ New conversation",
                elem_id="new-chat"
            )

            search = gr.Textbox(
                placeholder="Search conversations...",
                show_label=False,
                container=False
            )

            gr.Markdown("**RECENT CHATS**")

            recent_chats = gr.Radio(
              choices=[],
              show_label=False,
              container=False,
              interactive=True,
              elem_id="recent-chat-list"
            )
            clear_button = gr.Button(
                "Clear conversation"
            )

            gr.Markdown("---")

            with gr.Accordion("⚙ Settings", open=False):

                instructions = gr.Textbox(
                    label="Custom instructions",
                    placeholder="How should Elora respond?",
                    lines=4
                )

                save_button = gr.Button(
                    "Save preferences"
                )

                reset_button = gr.Button(
                    "Reset preferences"
                )

                settings_status = gr.Markdown("")

            with gr.Accordion("✧ About Elora", open=False):
                gr.Markdown("""
                **Elora — Your Personal AI Space**

                A conversational Generative AI application
                powered by Groq.

                Developed as part of the Codomax
                Generative AI Internship.
                """)

        # MAIN CHAT WORKSPACE

        with gr.Column(
            scale=5,
            elem_id="main-panel"
        ):

            gr.HTML("""
                <div id="topbar">
                    Elora AI
                </div>
            """)

            with gr.Column(
                visible=True,
                elem_id="welcome-panel"
            ) as welcome_panel:

                gr.HTML("""
                    <div id="welcome">
                        <div class="symbol">✧</div>
                        <div class="eyebrow">
                            WELCOME TO ELORA
                        </div>
                        <h1>
                            A little space for big ideas.
                        </h1>
                        <p>
                            Ask anything, explore ideas,
                            and make something wonderful.
                        </p>
                    </div>
                """)

                with gr.Row():

                    prompt1 = gr.Button(
                        "✧ Explain a concept",
                        elem_classes=["prompt-button"]
                    )

                    prompt2 = gr.Button(
                        "✎ Help me write",
                        elem_classes=["prompt-button"]
                    )

                with gr.Row():

                    prompt3 = gr.Button(
                        "⌘ Generate Python code",
                        elem_classes=["prompt-button"]
                    )

                    prompt4 = gr.Button(
                        "♡ Brainstorm ideas",
                        elem_classes=["prompt-button"]
                    )

            chatbot = gr.Chatbot(
                value=[],
                height=500,
                visible=False,
                show_label=False,
                layout="bubble",
                elem_id="chat-window"
            )

            with gr.Row(elem_id="composer"):

                message_input = gr.Textbox(
                    placeholder="Ask Elora anything...",
                    show_label=False,
                    container=False,
                    lines=2,
                    max_lines=5,
                    scale=12,
                    elem_id="message-input"
                )

                send_button = gr.Button(
                    "↑",
                    scale=1,
                    min_width=44,
                    elem_id="send-button"
                )

            gr.HTML("""
                <div id="disclaimer">
                    Elora can make mistakes.
                    Verify important information.
                </div>
            """)

            token_status = gr.Markdown("")


    # ======================================
    # 7. EVENT CONNECTIONS
    # ======================================

    chat_inputs = [
        message_input,
        chats_state,
        active_chat,
        saved_instructions
    ]

    chat_outputs = [
        chats_state,
        active_chat,
        chatbot,
        recent_chats,
        welcome_panel,
        chatbot,
        message_input,
        token_status
    ]

    send_button.click(
        send_message,
        inputs=chat_inputs,
        outputs=chat_outputs
    )

    message_input.submit(
        send_message,
        inputs=chat_inputs,
        outputs=chat_outputs
    )

    new_button.click(
        start_chat,
        inputs=[chats_state],
        outputs=chat_outputs
    )

    recent_chats.input(
        load_chat,
        inputs=[recent_chats, chats_state],
        outputs=[
            active_chat,
            chatbot,
            welcome_panel,
            chatbot,
            token_status
        ]
    )

    search.change(
        search_chats,
        inputs=[search, chats_state],
        outputs=[recent_chats]
    )

    clear_button.click(
        clear_chat,
        inputs=[chats_state, active_chat],
        outputs=[
            chats_state,
            chatbot,
            recent_chats,
            welcome_panel,
            chatbot,
            token_status
        ]
    )

    save_button.click(
        save_instructions,
        inputs=[instructions],
        outputs=[saved_instructions, settings_status]
    )

    reset_button.click(
        reset_instructions,
        outputs=[
            instructions,
            saved_instructions,
            settings_status
        ]
    )

    prompt1.click(
        lambda: "Explain the concept of ",
        outputs=message_input
    )

    prompt2.click(
        lambda: "Help me write ",
        outputs=message_input
    )

    prompt3.click(
        lambda: "Write Python code for ",
        outputs=message_input
    )

    prompt4.click(
        lambda: "Help me brainstorm ideas for ",
        outputs=message_input
    )


# ==========================================
# 8. LAUNCH ELORA
# ==========================================

if __name__ == "__main__":
    elora.queue()

    elora.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        css=custom_css,
        theme=gr.themes.Soft()
    )