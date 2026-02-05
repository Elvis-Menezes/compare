# Parlant vs LangGraph Latency Comparison Experiment

A controlled experiment comparing end-to-end response latency between two chatbot frameworks: **Parlant** and **LangGraph (LangChain)**.

## Objective

Measure framework-induced latency while controlling for model variance by using:
- Same OpenAI model (gpt-4o)
- Same temperature (0.0) and max_tokens (512)
- Identical guidelines and prompts
- Same user journeys and inputs

## Project Structure

```
compare/
├── config.py              # Shared configuration constants
├── parlant_bot.py         # Parlant implementation
├── langgraph_bot.py       # LangGraph implementation
├── runner.py              # Experiment orchestration
├── measure.py             # Latency measurement utilities
├── visualize.py           # Visualization generation
├── results/
│   ├── raw_results.json   # Full experiment data
│   └── summary.csv        # Aggregated metrics
├── requirements.txt       # Dependencies
└── README.md              # This file
```

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Environment Variables

```bash
export OPENAI_API_KEY="your-api-key-here"
```

Or create a `.env` file:
```
OPENAI_API_KEY=your-api-key-here
```

## Running the Experiment

### Full Experiment

```bash
python runner.py
```

This will:
1. Run warm-up iterations (3 per framework/journey)
2. Execute 30 measured runs per framework/journey
3. Save results to `results/raw_results.json`
4. Generate summary statistics

### Quick Test (5 runs)

```bash
python runner.py --runs 5 --warmup 1
```

### Generate Visualizations

```bash
python visualize.py
```

This generates:
- `results/latency_comparison.png` - 4-panel visualization
- `results/summary_stats.txt` - Statistical summary

## Guidelines

Both frameworks implement these 5 guidelines:

| # | Condition | Action |
|---|-----------|--------|
| 1 | User greets or starts conversation | Respond briefly, ask how to help |
| 2 | Request is ambiguous | Ask one clarifying question |
| 3 | User asks about a process | Provide numbered steps (max 5) |
| 4 | User requests an action | Summarize and ask for confirmation |
| 5 | User says goodbye | Thank them, offer future help |

## User Journeys

### Journey A: Product Recommendation (4 turns)
- Turn 1: "Hi there" → Greeting
- Turn 2: "I need help choosing a laptop" → Clarification
- Turn 3: "Programming, budget $1500" → Step-by-step
- Turn 4: "I'll go with option 2, thanks!" → Confirmation + Close

### Journey B: Account Setup (4 turns)
- Turn 1: "Hello, I need help setting up my account" → Greeting + Clarification
- Turn 2: "I want to set up two-factor authentication" → Step-by-step
- Turn 3: "Got it. Please enable it for my account" → Confirmation
- Turn 4: "Yes, confirmed. Goodbye!" → Close

## Metrics Collected

- **latency_ms**: Time from request to complete response (milliseconds)
- **response_length**: Character count of response
- **framework**: parlant or langgraph
- **journey_id**: A or B
- **run_number**: 1-30
- **turn_number**: 1-4

## Fairness Controls

- **Warm-up runs**: 3 iterations discarded before measurement
- **Cooldown**: 2-second delay between API calls
- **Order randomization**: Framework order randomized per run
- **Fresh sessions**: New conversation session per run
- **Same environment**: Single machine, single session

## Interpreting Results

| Outcome | Likely Cause |
|---------|--------------|
| Parlant slower | Guideline Matcher overhead |
| LangGraph slower | Graph traversal overhead |
| Similar | Framework overhead negligible vs API latency |

## License

MIT
