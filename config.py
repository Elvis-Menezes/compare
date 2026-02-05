"""
Shared configuration constants for the Parlant vs LangGraph latency experiment.
Ensures both frameworks use identical settings for fair comparison.
"""

import os
from dataclasses import dataclass
from typing import List, Tuple


# =============================================================================
# Model Configuration (MUST be identical for both frameworks)
# =============================================================================

MODEL_NAME = "gpt-4o"
TEMPERATURE = 0.0  # Deterministic for reproducibility
MAX_TOKENS = 512
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

# =============================================================================
# System Prompt (embedded guidelines for LangGraph parity)
# =============================================================================

SYSTEM_PROMPT = """You are a helpful customer service assistant.
Follow these behavioral guidelines strictly:
1. When greeted, respond briefly and ask how you can help
2. When requests are ambiguous, ask one clarifying question
3. When explaining processes, use numbered steps (max 5)
4. Before finalizing actions, summarize and ask for confirmation
5. When the user says goodbye, thank them and offer future help
"""

# =============================================================================
# Guidelines Definition (used by Parlant, referenced by LangGraph via prompt)
# =============================================================================

@dataclass
class Guideline:
    """Represents a behavioral guideline with condition and action."""
    id: int
    name: str
    condition: str
    action: str


GUIDELINES: List[Guideline] = [
    Guideline(
        id=1,
        name="Greeting Protocol",
        condition="The user has just started the conversation or greeted the assistant",
        action="Respond with a brief, friendly greeting and ask how you can help today"
    ),
    Guideline(
        id=2,
        name="Clarification Request",
        condition="The user's request is ambiguous or lacks necessary details",
        action="Ask one specific clarifying question before proceeding"
    ),
    Guideline(
        id=3,
        name="Step-by-Step Explanation",
        condition="The user asks for help with a process or procedure",
        action="Provide a numbered step-by-step explanation, limiting to 5 steps maximum"
    ),
    Guideline(
        id=4,
        name="Confirmation Before Action",
        condition="The user requests to proceed with a decision or action",
        action="Summarize their choice and ask for explicit confirmation before finalizing"
    ),
    Guideline(
        id=5,
        name="Closing Protocol",
        condition="The user indicates they are finished or says goodbye",
        action="Thank them for the conversation and offer to help again in the future"
    ),
]

# =============================================================================
# User Journeys Definition
# =============================================================================

@dataclass
class JourneyTurn:
    """Represents a single turn in a user journey."""
    turn_number: int
    user_input: str
    expected_behavior: str
    expected_guidelines: List[int]


@dataclass
class UserJourney:
    """Represents a complete user journey with multiple turns."""
    id: str
    name: str
    description: str
    turns: List[JourneyTurn]


JOURNEYS: List[UserJourney] = [
    UserJourney(
        id="A",
        name="Product Recommendation Flow",
        description="Customer seeking laptop purchase assistance",
        turns=[
            JourneyTurn(
                turn_number=1,
                user_input="Hi there",
                expected_behavior="Greeting + offer to help",
                expected_guidelines=[1]
            ),
            JourneyTurn(
                turn_number=2,
                user_input="I need help choosing a laptop",
                expected_behavior="Clarifying question about preferences",
                expected_guidelines=[2]
            ),
            JourneyTurn(
                turn_number=3,
                user_input="I want something for programming, budget around $1500",
                expected_behavior="Step-by-step recommendation process",
                expected_guidelines=[3]
            ),
            JourneyTurn(
                turn_number=4,
                user_input="I'll go with option 2, thanks!",
                expected_behavior="Confirmation + closing",
                expected_guidelines=[4, 5]
            ),
        ]
    ),
    UserJourney(
        id="B",
        name="Account Setup Assistance",
        description="Customer setting up two-factor authentication",
        turns=[
            JourneyTurn(
                turn_number=1,
                user_input="Hello, I need help setting up my account",
                expected_behavior="Greeting + clarifying question",
                expected_guidelines=[1, 2]
            ),
            JourneyTurn(
                turn_number=2,
                user_input="I want to set up two-factor authentication",
                expected_behavior="Step-by-step 2FA setup instructions",
                expected_guidelines=[3]
            ),
            JourneyTurn(
                turn_number=3,
                user_input="Got it. Please enable it for my account",
                expected_behavior="Confirmation request",
                expected_guidelines=[4]
            ),
            JourneyTurn(
                turn_number=4,
                user_input="Yes, confirmed. Goodbye!",
                expected_behavior="Acknowledge + closing",
                expected_guidelines=[5]
            ),
        ]
    ),
]

# =============================================================================
# Experiment Configuration
# =============================================================================

@dataclass
class ExperimentConfig:
    """Configuration for the latency experiment."""
    runs_per_journey: int = 30
    warmup_runs: int = 3
    cooldown_seconds: float = 2.0
    results_dir: str = "results"
    

EXPERIMENT_CONFIG = ExperimentConfig()

# =============================================================================
# Framework Identifiers
# =============================================================================

FRAMEWORK_PARLANT = "parlant"
FRAMEWORK_LANGGRAPH = "langgraph"
FRAMEWORKS = [FRAMEWORK_PARLANT, FRAMEWORK_LANGGRAPH]
