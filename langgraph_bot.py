"""
LangGraph Bot Implementation for Latency Experiment.

This module implements a chatbot using the LangGraph framework with
configuration equivalent to the Parlant implementation for fair comparison.
"""

from typing import Annotated, List, Dict, Any, Optional
from dataclasses import dataclass
import operator

from config import (
    MODEL_NAME,
    TEMPERATURE,
    MAX_TOKENS,
    SYSTEM_PROMPT,
)


@dataclass
class LangGraphResponse:
    """Wrapper for LangGraph response data."""
    content: str
    response_length: int


class LangGraphBot:
    """
    LangGraph-based chatbot for latency testing.
    
    Uses a simple StateGraph with a single chatbot node that
    invokes the LLM with the system prompt containing guidelines.
    This provides architectural parity with Parlant's approach.
    """
    
    def __init__(self):
        self._graph = None
        self._llm = None
        self._state = None
        self._initialized = False
        
    def initialize(self) -> None:
        """
        Initialize the LangGraph components.
        
        This sets up:
        1. OpenAI LLM with same configuration as Parlant
        2. StateGraph with chatbot node
        3. Compiled graph for execution
        """
        try:
            from langgraph.graph import StateGraph, START, END
            from langchain_openai import ChatOpenAI
            from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
            from typing import TypedDict
        except ImportError:
            raise ImportError(
                "LangGraph/LangChain not installed. Run: pip install langgraph langchain-openai"
            )
        
        # Store imports for later use
        self._SystemMessage = SystemMessage
        self._HumanMessage = HumanMessage
        self._AIMessage = AIMessage
        
        # Create LLM with same configuration as Parlant
        self._llm = ChatOpenAI(
            model=MODEL_NAME,
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        
        # Define state schema
        class ChatState(TypedDict):
            messages: Annotated[List, operator.add]
        
        self._ChatState = ChatState
        
        # Build the graph
        def chatbot_node(state: ChatState) -> Dict[str, Any]:
            """LLM node that processes messages and generates response."""
            # Prepend system message with guidelines
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
            response = self._llm.invoke(messages)
            return {"messages": [response]}
        
        # Create and compile graph
        graph_builder = StateGraph(ChatState)
        graph_builder.add_node("chatbot", chatbot_node)
        graph_builder.add_edge(START, "chatbot")
        graph_builder.add_edge("chatbot", END)
        
        self._graph = graph_builder.compile()
        self._initialized = True
        
    def create_session(self) -> None:
        """
        Create a new conversation session.
        
        Resets the message state for a fresh conversation.
        """
        if not self._initialized:
            raise RuntimeError("Bot not initialized. Call initialize() first.")
        
        self._state = {"messages": []}
        
    def send_message(self, user_message: str) -> LangGraphResponse:
        """
        Send a message and get the response.
        
        Args:
            user_message: The user's input text
            
        Returns:
            LangGraphResponse with content and metadata
        """
        if self._state is None:
            raise RuntimeError("No active session. Call create_session() first.")
        
        # Add user message to state
        self._state["messages"].append(
            self._HumanMessage(content=user_message)
        )
        
        # Invoke graph
        result = self._graph.invoke(self._state)
        
        # Update state with result
        self._state = result
        
        # Extract response content from last message
        last_message = result["messages"][-1]
        content = last_message.content if hasattr(last_message, 'content') else str(last_message)
        
        return LangGraphResponse(
            content=content,
            response_length=len(content)
        )
    
    def close_session(self) -> None:
        """Close the current session."""
        self._state = None
        
    def shutdown(self) -> None:
        """Clean shutdown of LangGraph components."""
        self._graph = None
        self._llm = None
        self._state = None
        self._initialized = False


class MockLangGraphBot:
    """
    Mock LangGraph bot for testing without actual API calls.
    
    Simulates the LangGraph interface with deterministic responses
    for testing the experiment infrastructure.
    """
    
    def __init__(self):
        self._state = None
        
    def initialize(self) -> None:
        """Mock initialization."""
        pass
        
    def create_session(self) -> None:
        """Create a mock session."""
        self._state = {"messages": []}
        
    def send_message(self, user_message: str) -> LangGraphResponse:
        """
        Send a message and get a mock response.
        
        Returns guideline-appropriate responses based on keywords.
        """
        if self._state is None:
            raise RuntimeError("No active session.")
        
        self._state["messages"].append({"role": "user", "content": user_message})
        
        # Generate mock response based on user input
        content = self._generate_mock_response(user_message)
        
        self._state["messages"].append({"role": "assistant", "content": content})
        
        return LangGraphResponse(
            content=content,
            response_length=len(content)
        )
    
    def _generate_mock_response(self, user_message: str) -> str:
        """Generate guideline-appropriate mock responses."""
        lower_msg = user_message.lower()
        
        # Guideline 1: Greeting
        if any(word in lower_msg for word in ["hi", "hello", "hey"]):
            if "help" in lower_msg or "setting" in lower_msg:
                # Combined greeting + clarification
                return (
                    "Hello! I'd be happy to help you with your account setup. "
                    "Could you please tell me which specific aspect you need help with?"
                )
            return "Hello! How can I help you today?"
        
        # Guideline 2: Clarification
        if "laptop" in lower_msg and "choosing" in lower_msg:
            return (
                "I'd be happy to help you find the right laptop! "
                "What will you primarily use it for - work, gaming, or general use?"
            )
        
        # Guideline 3: Step-by-step
        if "two-factor" in lower_msg or "2fa" in lower_msg or "programming" in lower_msg:
            if "programming" in lower_msg:
                return (
                    "Here are laptop recommendations for programming under $1500:\n\n"
                    "1. MacBook Air M2 - Great for most development\n"
                    "2. ThinkPad X1 Carbon - Excellent Linux support\n"
                    "3. Dell XPS 15 - Good balance of power and portability\n"
                    "4. Framework Laptop - Highly customizable\n"
                    "5. ASUS ZenBook 14 - Budget-friendly option"
                )
            return (
                "Here's how to set up two-factor authentication:\n\n"
                "1. Go to Account Settings > Security\n"
                "2. Click 'Enable Two-Factor Authentication'\n"
                "3. Choose your preferred method (app or SMS)\n"
                "4. Scan the QR code with your authenticator app\n"
                "5. Enter the verification code to confirm"
            )
        
        # Guideline 4: Confirmation
        if "enable" in lower_msg or "option 2" in lower_msg or "go with" in lower_msg:
            if "enable" in lower_msg:
                return (
                    "Just to confirm: You'd like me to enable two-factor authentication "
                    "for your account. This will require a verification code each time "
                    "you log in. Do you want to proceed? (yes/no)"
                )
            return (
                "Great choice! You've selected the ThinkPad X1 Carbon. "
                "It's an excellent laptop for programming with great Linux support. "
                "Would you like me to provide more details or proceed with this option?"
            )
        
        # Guideline 5: Closing
        if any(word in lower_msg for word in ["goodbye", "bye", "thanks", "confirmed"]):
            if "confirmed" in lower_msg or "yes" in lower_msg:
                return (
                    "Two-factor authentication has been enabled for your account. "
                    "Thank you for taking this important security step! "
                    "If you need any help in the future, feel free to reach out. Goodbye!"
                )
            return (
                "You're welcome! Thank you for chatting with me today. "
                "If you have any other questions in the future, don't hesitate to ask. "
                "Have a great day!"
            )
        
        # Default response
        return "I understand. Could you please provide more details about what you need help with?"
    
    def close_session(self) -> None:
        """Close the mock session."""
        self._state = None
        
    def shutdown(self) -> None:
        """Mock shutdown."""
        self._state = None


def create_langgraph_bot(use_mock: bool = False) -> LangGraphBot | MockLangGraphBot:
    """
    Factory function to create a LangGraph bot.
    
    Args:
        use_mock: If True, return a mock bot for testing
        
    Returns:
        LangGraphBot or MockLangGraphBot instance
    """
    if use_mock:
        return MockLangGraphBot()
    return LangGraphBot()


# =============================================================================
# Test Code
# =============================================================================

def _test_mock_bot():
    """Test the mock bot implementation."""
    bot = create_langgraph_bot(use_mock=True)
    bot.initialize()
    bot.create_session()
    
    test_messages = [
        "Hi there",
        "I need help choosing a laptop",
        "I want something for programming, budget around $1500",
        "I'll go with option 2, thanks!",
    ]
    
    print("Testing MockLangGraphBot:")
    print("-" * 50)
    
    for msg in test_messages:
        response = bot.send_message(msg)
        print(f"User: {msg}")
        print(f"Bot: {response.content}")
        print(f"Length: {response.response_length}")
        print("-" * 50)
    
    bot.close_session()
    bot.shutdown()


if __name__ == "__main__":
    _test_mock_bot()
