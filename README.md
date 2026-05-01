# Vera Bot — magicpin AI Challenge Submission

## Approach

**Architecture**: Single-prompt LLM composer with deterministic routing and multi-turn conversation management.

The bot uses Claude Sonnet as its backbone with a carefully engineered system prompt that encodes all 11 hard rules, 8 compulsion levers, and the 5 anti-patterns identified in the challenge brief.

### Composition pipeline (`/v1/tick`)

```
trigger → merchant lookup → category lookup → (optional) customer lookup
         ↓
   structured prompt (400–700 tokens)
         ↓
   LLM compose (temperature=0, deterministic)
         ↓
   JSON parse + suppression check + anti-repetition guard
         ↓
   action emitted
```

### Reply pipeline (`/v1/reply`)

Before hitting the LLM, a fast heuristic layer runs:
- **Auto-reply detector**: keyword pattern matching for WA Business canned responses
- **Stop-intent detector**: opt-out phrasing
- **Action-intent detector**: yes/confirm/proceed phrasing

This allows:
- Immediate `end` on stop-intent (no LLM call wasted)
- Immediate `end` after 2+ consecutive auto-replies
- Routing context to the LLM ("merchant said YES → deliver what was promised")

### What the LLM prompt does well

1. **Specificity anchoring**: Passes real numbers from merchant context (CTR, views, calls, delta_7d) and trigger payload (molecule names, competitor distance, research stats) directly into the prompt with explicit instruction to use them.

2. **Voice matching**: System prompt names the exact tone per category (clinical-peer for dentists, warm-practical for salons, operator-to-operator for restaurants, motivating-coach for gyms, community-pharmacist for pharmacies) and passes the category's `voice.taboos` directly.

3. **Language routing**: Detects `"hi"` in `identity.languages` and instructs the LLM to use Hindi-English code-mix. For customer-facing messages, `language_pref` from CustomerContext overrides.

4. **Trigger intent routing**: The trigger `kind` drives what the LLM is asked to do: `active_planning_intent` → deliver a drafted artifact; `perf_spike` → capitalize now; `perf_dip` → diagnose + fix; `competitor_opened` → frame merchant's moat; `recall_due` → book the slot.

### Model choice: Claude Sonnet

- **Why**: Best balance of instruction-following fidelity (respects the single-CTA constraint), Hindi-English fluency, and response latency (well under 30s per call).
- **Temperature=0**: Fully deterministic. Same inputs always produce the same output, which satisfies the judge's repeatability requirement.

## Tradeoffs

| Decision | What I chose | What I gave up |
|---|---|---|
| LLM backend | Anthropic Claude Sonnet | Could use a fine-tuned open-source model for faster local inference |
| State storage | In-memory dict | Crashes lose state; fine for a 60-min test window, not for production |
| Routing layer | Heuristic keywords before LLM | More complex ML intent classifier would be more robust |
| Prompt design | Single large prompt | Two-stage (signal selection → composition) might score higher on Decision Quality |
| Context compression | Passes last 3 Vera turns | Full conversation history would help multi-turn coherence |

## What additional context would have helped most

1. **Real-time slot data**: The `appointment_tomorrow` trigger payloads were placeholders. Actual booked slot times + available alternatives would have made customer-facing messages significantly more specific.

2. **Merchant conversation history depth**: Only the last 2–3 turns were available. Knowing what topics were *already covered* in prior sessions would prevent redundant nudges.

3. **Peer density / locality competition map**: Knowing "3 other dentists within 500m" vs "only dentist in 2km" changes the competitive framing substantially.

4. **Review text snippets**: The `review_themes` structure had themes + sentiment but limited quote data. Full review text would enable much more specific social-proof anchoring.

## Running the bot

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
uvicorn bot:app --host 0.0.0.0 --port 8080
```

Health check: `curl http://localhost:8080/v1/healthz`

## File index

| File | Purpose |
|---|---|
| `bot.py` | Main FastAPI application — all 5 endpoints |
| `submission.jsonl` | 30 pre-composed test pair responses |
| `generate_submission.py` | Script that generated submission.jsonl (requires API key) |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |
