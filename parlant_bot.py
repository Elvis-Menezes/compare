"""
Parlant Bot Implementation for Latency Experiment.

This module implements a chatbot using the Parlant framework with 5 guidelines
configured for fair comparison against LangGraph.
"""

import asyncio
from typing import Optional
from dataclasses import dataclass

from config import (
    GUIDELINES,
    SYSTEM_PROMPT,
)


@dataclass
class ParlantResponse:
    """Wrapper for Parlant response data."""
    content: str
    response_length: int


class ParlantBot:
    """
    Parlant-based chatbot for latency testing.
    
    Uses Parlant's guideline system to control agent behavior.
    """
    
    def __init__(self, host: str = "localhost", port: int = 8800):
        self._host = host
        self._port = port
        self._server = None
        self._agent = None
        self._client = None
        self._session_id: Optional[str] = None
        self._initialized = False
        self._server_task: Optional[asyncio.Task] = None
        
    async def initialize(self) -> None:
        """
        Initialize the Parlant server, agent, and guidelines.
        """
        try:
            from parlant.client import AsyncParlantClient as Client
            import parlant.sdk as p
        except ImportError:
            raise ImportError(
                "Parlant SDK not installed. Run: pip install parlant"
            )
        
        # Store imports for later use
        self._p = p
        self._Client = Client
        
        # Create server with OpenAI as the NLP service
        self._server = p.Server(
            host=self._host,
            port=self._port,
            nlp_service=p.NLPServices.openai,  # LLM configured at server level
        )
        
        # Start server setup
        await self._server.__aenter__()
        
        # Create agent
        self._agent = await self._server.create_agent(
            name="LatencyTestAgent",
            description=SYSTEM_PROMPT,
        )
        
        # Add all guidelines
        for guideline in GUIDELINES:
            await self._agent.create_guideline(
                condition=guideline.condition,
                action=guideline.action,
            )
        
        # Start the server in a background task
        self._server_task = asyncio.create_task(self._run_server())
        
        # Wait for server to be ready
        await self._server.ready.wait()
        
        # Create HTTP client
        self._client = Client(base_url=f"http://{self._host}:{self._port}")
        
        self._initialized = True
    
    async def _run_server(self) -> None:
        """Run the server (blocks until cancelled)."""
        try:
            await self._server.__aexit__(None, None, None)
        except asyncio.CancelledError:
            pass
        
    async def create_session(self) -> None:
        """
        Create a new conversation session.
        """
        if not self._initialized:
            raise RuntimeError("Bot not initialized. Call initialize() first.")
        
        # Create session via HTTP API
        session = await self._client.sessions.create(
            agent_id=self._agent.id,
            allow_greeting=False,
        )
        self._session_id = session.id
        
    async def send_message(self, user_message: str) -> ParlantResponse:
        """
        Send a message and get the response.
        """
        if self._session_id is None:
            raise RuntimeError("No active session. Call create_session() first.")
        
        # Send message via HTTP API
        event = await self._client.sessions.create_event(
            session_id=self._session_id,
            kind="message",
            source="customer",
            message=user_message,
        )
        
        # Wait for response
        agent_messages = await self._client.sessions.list_events(
            session_id=self._session_id,
            min_offset=event.offset,
            source="ai_agent",
            kinds="message",
            wait_for_data=30,
        )
        
        if not agent_messages:
            raise RuntimeError("No response received from agent")
        
        # Extract message content from response
        content = agent_messages[0].model_dump().get("data", {}).get("message", "")
        
        return ParlantResponse(
            content=content,
            response_length=len(content)
        )
    
    async def close_session(self) -> None:
        """Close the current session."""
        self._session_id = None
        
    async def shutdown(self) -> None:
        """Clean shutdown of the Parlant server."""
        if self._server_task is not None:
            self._server_task.cancel()
            try:
                await self._server_task
            except asyncio.CancelledError:
                pass
            
        self._server = None
        self._agent = None
        self._client = None
        self._session_id = None
        self._initialized = False


class MockParlantBot:
    """
    Mock Parlant bot for testing without actual API calls.
    
    Simulates the Parlant interface with deterministic responses
    for testing the experiment infrastructure.
    """
    
    def __init__(self, host: str = "localhost", port: int = 8800):
        self._session_active = False
        self._conversation_history = []
        
    async def initialize(self) -> None:
        """Mock initialization."""
        pass
        
    async def create_session(self) -> None:
        """Create a mock session."""
        self._session_active = True
        self._conversation_history = []
        
    async def send_message(self, user_message: str) -> ParlantResponse:
        """
        Send a message and get a mock response.
        
        Returns guideline-appropriate responses based on keywords.
        """
        if not self._session_active:
            raise RuntimeError("No active session.")
        
        self._conversation_history.append({"role": "user", "content": user_message})
        
        # Generate mock response based on user input
        content = self._generate_mock_response(user_message)
        
        self._conversation_history.append({"role": "assistant", "content": content})
        
        return ParlantResponse(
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
    
    async def close_session(self) -> None:
        """Close the mock session."""
        self._session_active = False
        self._conversation_history = []
        
    async def shutdown(self) -> None:
        """Mock shutdown."""
        self._session_active = False


def create_parlant_bot(use_mock: bool = False, host: str = "localhost", port: int = 8800) -> ParlantBot | MockParlantBot:
    """
    Factory function to create a Parlant bot.
    
    Args:
        use_mock: If True, return a mock bot for testing
        host: Server host address
        port: Server port
        
    Returns:
        ParlantBot or MockParlantBot instance
    """
    if use_mock:
        return MockParlantBot(host=host, port=port)
    return ParlantBot(host=host, port=port)


# =============================================================================
# Test Code
# =============================================================================

async def _test_mock_bot():
    """Test the mock bot implementation."""
    bot = create_parlant_bot(use_mock=True)
    await bot.initialize()
    await bot.create_session()
    
    test_messages = [
        "Hi there",
        "I need help choosing a laptop",
        "I want something for programming, budget around $1500",
        "I'll go with option 2, thanks!",
    ]
    
    print("Testing MockParlantBot:")
    print("-" * 50)
    
    for msg in test_messages:
        response = await bot.send_message(msg)
        print(f"User: {msg}")
        print(f"Bot: {response.content}")
        print(f"Length: {response.response_length}")
        print("-" * 50)
    
    await bot.close_session()
    await bot.shutdown()


if __name__ == "__main__":
    asyncio.run(_test_mock_bot())
