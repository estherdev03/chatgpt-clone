import asyncio
import base64
from agents import (
    Agent,
    FileSearchTool,
    ImageGenerationTool,
    Runner,
    SQLiteSession,
    WebSearchTool,
    CodeInterpreterTool,
    HostedMCPTool,
    agent,
)
from agents.mcp import MCPServerStdio
from openai import OpenAI
import streamlit as st
import dotenv

dotenv.load_dotenv()
client = OpenAI()

VECTOR_STORE_ID = "vs_6a20e5a0a84c8191b44b037af26b55ee"


# Agent logic
class PatchedSession(SQLiteSession):
    async def get_items(self, limit=None):
        items = await super().get_items(limit)
        cleaned = []
        for item in items:
            if item.get("type") == "image_generation_call":
                item = {
                    k: item[k] for k in ("type", "id", "result", "status") if k in item
                }
            cleaned.append(item)
        return cleaned


if "session" not in st.session_state:
    st.session_state["session"] = PatchedSession(
        "chat-history", "chat-gpt-clone-memory.db"
    )

session = st.session_state["session"]


def update_status(status_container, event):
    status_messages = {
        # Web search
        "response.web_search_call.completed": ("Web search completed.", "complete"),
        "response.web_search_call.in_progress": (
            "Starting web search...",
            "running",
        ),
        "response.web_search_call.searching": (
            "Web search in progress...",
            "running",
        ),
        # File search
        "response.file_search_call.completed": ("File search completed.", "complete"),
        "response.file_search_call.in_progress": (
            "Starting file search...",
            "running",
        ),
        "response.file_search_call.searching": (
            "File search in progress...",
            "running",
        ),
        # Image generation
        "response.image_generation_call.completed": (
            "Image generation completed.",
            "complete",
        ),
        "response.image_generation_call.in_progress": (
            "Starting image generation...",
            "running",
        ),
        "response.image_generation_call.generating": (
            "Image generation in progress...",
            "running",
        ),
        # Code interpreter
        "response.code_interpreter_call_code.done": ("Ran code", "complete"),
        "response.code_interpreter_call.completed": ("Ran code", "complete"),
        "response.code_interpreter_call.in_progress": ("Running code...", "complete"),
        "response.code_interpreter_call.interpreting": ("Running code...", "complete"),
        # MCP tool
        "response.mcp_call.completed": ("Called MCP tool", "complete"),
        "response.mcp_call.failed": (
            "Error calling MCP tool",
            "complete",
        ),
        "response.mcp_call.in_progress": (
            "Calling MCP tool",
            "running",
        ),
        "response.mcp_list_tools.completed": (
            "Listed MCP tools",
            "complete",
        ),
        "response.mcp_list_tools.failed": (
            "Error listing MCP tools",
            "complete",
        ),
        "response.mcp_list_tools.in_progress": (
            "Listing MCP tools",
            "running",
        ),
        # End event
        "response.completed": ("Thinking completed.", "complete"),
    }
    if event in status_messages:
        label, state = status_messages[event]
        status_container.update(label=label, state=state)


async def paint_history():
    messages = await session.get_items()
    for message in messages:
        if "role" in message:
            if message["role"] == "user":
                content = message["content"]
                if isinstance(content, str):
                    with st.chat_message(message["role"]):
                        st.write(content)
                elif isinstance(content, list):
                    for part in content:
                        if "image_url" in part:
                            with st.chat_message(message["role"]):
                                st.image(part["image_url"])
            else:
                if message["type"] == "message" and message["content"][0]["text"] != "":
                    with st.chat_message(message["role"]):
                        st.write(message["content"][0]["text"].replace("$", "\$"))
        elif "type" in message:
            # with st.chat_message("ai"):
            # if message["type"] == "web_search_call":
            #     st.write("Searching the web...")
            # elif message["type"] == "file_search_call":
            #     st.write("Searching the file...")
            if message["type"] == "image_generation_call":
                with st.chat_message("ai"):
                    st.image(base64.b64decode(message["result"]))
            elif message["type"] == "code_interpreter_call":
                with st.chat_message("ai"):
                    st.code(message["code"])
            elif message["type"] == "mcp_list_tools":
                with st.chat_message("ai"):
                    st.write(f"Listed {message["server_label"]} 's tools")
            elif message["type"] == "mcp_call":
                with st.chat_message("ai"):
                    st.write(
                        f"Called {message["server_label"]} 's {message["name"]} with args: {message["arguments"]}"
                    )


asyncio.run(paint_history())


async def run_agent(message):
    yfinance_server = MCPServerStdio(
        params={
            "command": "uvx",
            "args": ["mcp-yahoo-finance"],
        },
        cache_tools_list=True,
        client_session_timeout_seconds=30,
    )
    timezone_server = MCPServerStdio(
        params={
            "command": "uvx",
            "args": ["mcp-server-time", "--local-timezone=America/New_York"],
        }
    )

    async with yfinance_server, timezone_server:
        agent = Agent(
            mcp_servers=[
                yfinance_server,
                timezone_server,
            ],
            name="ChatGPT Clone",
            instructions="""
            You are a polite and helpful assistant. You're always try your best to provide the best experience to user. 
            You have the following tools to use:
                - Web Search Tool: Use this when the user ask questions that are not in your training data or learn about current events.
                - File Search Tool: Use this tool when the user asks a question about facts related to themselves. Or when they ask questions about specific files.
                - Code Interpreter Tool: Use this tool when you need to write and run code to answer the user's questions.
            """,
            tools=[
                WebSearchTool(),
                FileSearchTool(
                    vector_store_ids=[
                        VECTOR_STORE_ID,
                    ],
                    max_num_results=3,
                ),
                ImageGenerationTool(
                    tool_config={
                        "type": "image_generation",
                        "quality": "low",
                        "output_format": "jpeg",
                        "moderation": "low",
                        "partial_images": 1,
                        "size": "1024x1024",
                    }
                ),
                CodeInterpreterTool(
                    tool_config={
                        "type": "code_interpreter",
                        "container": {
                            "type": "auto",
                        },
                    }
                ),
                HostedMCPTool(
                    tool_config={
                        "server_url": "https://mcp.context7.com/mcp",
                        "type": "mcp",
                        "server_label": "Context7",
                        "server_description": "Use this to get the docs from software projects.",
                        "require_approval": "never",
                    }
                ),
            ],
        )
        with st.chat_message("ai"):
            status_container = st.status("", expanded=False)
            code_placeholder = st.empty()
            image_placeholder = st.empty()
            text_placeholder = st.empty()
            response = ""
            code_response = ""
            stream = Runner.run_streamed(
                agent,
                message,
                session=session,
            )

            st.session_state["code_placeholder"] = code_placeholder
            st.session_state["image_placeholder"] = image_placeholder
            st.session_state["text_placeholder"] = text_placeholder

            async for event in stream.stream_events():
                if event.type == "raw_response_event":
                    update_status(status_container, event.data.type)
                    if event.data.type == "response.output_text.delta":
                        response += event.data.delta
                        text_placeholder.write(response.replace("$", "\$"))
                    elif event.data.type == "response.code_interpreter_call_code.delta":
                        code_response += event.data.delta
                        code_placeholder.code(code_response)
                    elif (
                        event.data.type
                        == "response.image_generation_call.partial_image"
                    ):
                        image = base64.b64decode(event.data.partial_image_b64)
                        image_placeholder.image(image)


# UI
prompt = st.chat_input(
    "Write a message for your assistant",
    accept_file=True,
    file_type=[
        "txt",
        "jpg",
        "jpeg",
        "png",
    ],
)
if prompt:

    if "code_placeholder" in st.session_state:
        st.session_state["code_placeholder"].empty()
    if "text_placeholder" in st.session_state:
        st.session_state["text_placeholder"].empty()
    if "image_placeholder" in st.session_state:
        st.session_state["image_placeholder"].empty()

    for file in prompt.files:
        if file.type.startswith("text/"):
            with st.chat_message("ai"):
                with st.status("Uploading file...") as status:
                    uploaded_file = client.files.create(
                        file=(file.name, file.getvalue()),
                        purpose="user_data",
                    )
                    status.update(label="Attaching file...")
                    client.vector_stores.files.create(
                        vector_store_id=VECTOR_STORE_ID,
                        file_id=uploaded_file.id,
                    )
                    status.update(label="File uploaded", state="complete")
        elif file.type.startswith("image/"):
            with st.status("Uploading file...") as status:
                file_bytes = file.getvalue()
                base64_data = base64.b64encode(file_bytes).decode("utf-8")
                data_uri = f"data:{file.type};base64,{base64_data}"
                asyncio.run(
                    session.add_items(
                        [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "input_image",
                                        "detail": "auto",
                                        "image_url": data_uri,
                                    }
                                ],
                            },
                        ]
                    )
                )
                status.update(label="Image uploaded", state="complete")
            with st.chat_message("human"):
                st.image(data_uri)

    if prompt.text:
        with st.chat_message("human"):
            st.write(prompt.text)
        asyncio.run(run_agent(prompt.text))


with st.sidebar:
    reset = st.button("Reset memory")
    if reset:
        asyncio.run(session.clear_session())
    st.write(asyncio.run(session.get_items()))
