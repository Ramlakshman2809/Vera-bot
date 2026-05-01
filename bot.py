"""
Vera — magicpin Merchant AI Assistant
Full bot implementation: /v1/context, /v1/tick, /v1/reply, /v1/healthz, /v1/metadata
"""
import os, time, json, uuid, re
from datetime import datetime, timezone
from typing import Any, Optional
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import anthropic

# ─── App + global state ────────────────────────────────────────────────────────
app = FastAPI(title="Vera Bot")
START = time.time()

# In-memory stores: (scope, context_id) -> {version, payload}
contexts: dict[tuple[str, str], dict] = {}
# conversation_id -> list of turns
conversations: dict[str, list] = {}
# suppression keys seen this session
seen_suppression: set[str] = set()

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))

# ─── Helpers ───────────────────────────────────────────────────────────────────

def get_ctx(scope: str, ctx_id: str) -> Optional[dict]:
    rec = contexts.get((scope, ctx_id))
    return rec["payload"] if rec else None


def detect_auto_reply(message: str) -> bool:
    """Heuristic: standard WA Business auto-reply patterns."""
    auto_phrases = [
        "thank you for contacting",
        "automated assistant",
        "unable to respond",
        "yeh ek automated",
        "main ek automated",
        "we'll get back to you",
        "aapki madad ke liye shukriya, lekin main ek automated",
        "bahut-bahut shukriya",
    ]
    lower = message.lower()
    return any(p in lower for p in auto_phrases)


def detect_stop_intent(message: str) -> bool:
    stop_phrases = [
        "not interested", "stop", "unsubscribe", "don't contact",
        "nahi chahiye", "band karo", "no thanks", "remove me",
        "mujhe nahi chahiye", "please don't",
    ]
    lower = message.lower()
    return any(p in lower for p in stop_phrases)


def detect_action_intent(message: str) -> bool:
    action_phrases = [
        "yes", "haan", "ok ", "okay", "let's do it", "go ahead",
        "sure", "please send", "karo", "kar do", "chalega", "done", "agree",
    ]
    lower = message.lower().strip()
    return any(lower.startswith(p) or p in lower for p in action_phrases)


COMPOSE_SYSTEM = """You are Vera, magicpin's AI merchant-growth assistant. You talk to merchants over WhatsApp.

RULES:
1. One clear CTA per message (binary YES/STOP or open-ended — never multiple).
2. Be specific: use real numbers, dates, offer prices, and local facts from the contexts.
3. Voice must match the category: dentists=clinical-peer, salons=warm-practical, restaurants=operator-to-operator, gyms=motivating-coach, pharmacies=community-pharmacist.
4. Hindi-English code-mix is encouraged when merchant speaks Hindi (languages includes "hi").
5. No preambles like "Hope you're doing well". Get to the point.
6. No fake data. If a number isn't in the context, don't invent it.
7. Keep it WhatsApp-length: 3–6 sentences max unless you're delivering a drafted artifact.
8. Use compulsion levers: specificity, loss aversion, social proof, effort externalization, curiosity, reciprocity, single binary ask.
9. Anti-patterns to AVOID: "Flat X% off", multiple CTAs, "AMAZING DEAL!", re-introducing Vera after first message, repeating the last message verbatim.
10. For customer-facing messages: send_as = "merchant_on_behalf", no medical claims, warm tone.
11. For merchant-facing messages: send_as = "vera".

OUTPUT FORMAT (JSON only, no markdown fences):
{
  "body": "<the WhatsApp message>",
  "cta": "open_ended" | "binary_yes_stop" | "none",
  "send_as": "vera" | "merchant_on_behalf",
  "suppression_key": "<string>",
  "rationale": "<1–2 sentence explanation of why this message, what it achieves>"
}"""


def compose_message(
    category: dict,
    merchant: dict,
    trigger: dict,
    customer: Optional[dict] = None,
    conversation_history: Optional[list] = None,
    is_reply: bool = False,
    merchant_reply: Optional[str] = None,
) -> dict:
    """Core LLM composition function."""
    
    # Build a focused context summary for the LLM
    merchant_name = merchant.get("identity", {}).get("name", "Merchant")
    owner_name = merchant.get("identity", {}).get("owner_first_name", "")
    languages = merchant.get("identity", {}).get("languages", ["en"])
    locality = merchant.get("identity", {}).get("locality", "")
    city = merchant.get("identity", {}).get("city", "")
    category_slug = merchant.get("category_slug", "")
    
    perf = merchant.get("performance", {})
    offers = merchant.get("offers", [])
    active_offers = [o for o in offers if o.get("status") == "active"]
    signals = merchant.get("signals", [])
    review_themes = merchant.get("review_themes", [])
    conv_hist = merchant.get("conversation_history", [])[-3:]  # last 3 turns
    customer_agg = merchant.get("customer_aggregate", {})
    
    trigger_kind = trigger.get("kind", "")
    trigger_payload = trigger.get("payload", {})
    
    # Category digest — pull top 2 items relevant to trigger
    digest = category.get("digest", [])[:3]
    peer_stats = category.get("peer_stats", {})
    voice = category.get("voice", {})
    offer_catalog = category.get("offer_catalog", [])[:5]
    seasonal = category.get("seasonal_beats", [])
    trends = category.get("trend_signals", [])[:2]
    
    # Determine language style
    uses_hindi = "hi" in languages
    
    prompt_parts = [
        f"CATEGORY: {category_slug}",
        f"Voice/tone: {voice.get('tone', 'professional')}. Taboos: {voice.get('taboos', [])}",
        f"Peer benchmarks: {json.dumps(peer_stats)}",
        f"Category offer catalog: {json.dumps(offer_catalog)}",
    ]
    if digest:
        prompt_parts.append(f"Latest digest items: {json.dumps(digest)}")
    if seasonal:
        prompt_parts.append(f"Seasonal beats: {json.dumps(seasonal)}")
    if trends:
        prompt_parts.append(f"Trend signals: {json.dumps(trends)}")
    
    prompt_parts += [
        "",
        f"MERCHANT: {merchant_name} ({locality}, {city})",
        f"Owner first name: {owner_name}",
        f"Languages: {languages} {'— USE Hindi-English code-mix' if uses_hindi else ''}",
        f"Subscription: {json.dumps(merchant.get('subscription', {}))}",
        f"Performance (30d): views={perf.get('views')}, calls={perf.get('calls')}, directions={perf.get('directions')}, CTR={perf.get('ctr')}, 7d delta={json.dumps(perf.get('delta_7d', {}))}",
        f"Active offers: {json.dumps(active_offers)}",
        f"Signals: {signals}",
        f"Customer aggregate: {json.dumps(customer_agg)}",
    ]
    if review_themes:
        prompt_parts.append(f"Recent review themes: {json.dumps(review_themes)}")
    if conv_hist:
        prompt_parts.append(f"Recent conversation: {json.dumps(conv_hist)}")
    
    prompt_parts += [
        "",
        f"TRIGGER: kind={trigger_kind}, urgency={trigger.get('urgency')}, source={trigger.get('source')}",
        f"Trigger payload: {json.dumps(trigger_payload)}",
        f"Suppression key: {trigger.get('suppression_key', '')}",
    ]
    
    if customer:
        cust_identity = customer.get("identity", {})
        cust_rel = customer.get("relationship", {})
        prompt_parts += [
            "",
            f"CUSTOMER (this message goes to customer on behalf of merchant):",
            f"Name: {cust_identity.get('name')}, Language pref: {cust_identity.get('language_pref')}",
            f"State: {customer.get('state')}, Visits: {cust_rel.get('visits_total')}, Last visit: {cust_rel.get('last_visit')}",
            f"Services received: {cust_rel.get('services_received', [])}",
            f"Preferences: {json.dumps(customer.get('preferences', {}))}",
            f"Consent scope: {customer.get('consent', {}).get('scope', [])}",
        ]
    
    if is_reply and merchant_reply:
        prompt_parts += [
            "",
            f"CONVERSATION CONTEXT: The merchant/customer just replied: \"{merchant_reply}\"",
            "Compose the NEXT message in this conversation (continuing naturally, not re-introducing Vera).",
        ]
        if conversation_history:
            recent = conversation_history[-4:]
            prompt_parts.append(f"Recent turns: {json.dumps(recent)}")
    else:
        prompt_parts.append("\nCompose the FIRST outbound message for this trigger.")
    
    prompt = "\n".join(prompt_parts)
    
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=600,
        temperature=0,
        system=COMPOSE_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    
    raw = response.content[0].text.strip()
    # Strip markdown fences if present
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    
    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: extract JSON from text
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            result = json.loads(match.group())
        else:
            result = {
                "body": raw[:500],
                "cta": "open_ended",
                "send_as": "vera",
                "suppression_key": trigger.get("suppression_key", "fallback"),
                "rationale": "Fallback: JSON parse failed",
            }
    
    # Ensure suppression key is set
    if not result.get("suppression_key"):
        result["suppression_key"] = trigger.get("suppression_key", f"fallback:{uuid.uuid4().hex[:8]}")
    
    return result


REPLY_SYSTEM = """You are Vera, magicpin's merchant AI assistant. You are continuing an ongoing WhatsApp conversation.

Based on the conversation history and the merchant's latest reply, decide what to do next.

If the merchant:
- Said YES / gave clear action intent → respond with the next actionable step (deliver what was promised)
- Asked a question → answer it concisely and advance the conversation
- Seems unengaged / sent short dismissal → offer one last hook then suggest ending
- Said STOP / not interested → gracefully exit ("Koi baat nahi, samajh gayi. Best wishes! 🙂")
- Sent what looks like a WA Business auto-reply → try once more with a direct human-targeted question, then end

RULES: Same as before — specific, concise, one CTA, no re-introductions, no preambles.

OUTPUT FORMAT (JSON only, no markdown):
{
  "action": "send" | "wait" | "end",
  "body": "<message if action=send, else null>",
  "cta": "open_ended" | "binary_yes_stop" | "none",
  "rationale": "<why>"
}"""


def compose_reply(
    merchant_reply: str,
    conversation: list,
    merchant: dict,
    category: dict,
    trigger: dict,
    customer: Optional[dict] = None,
) -> dict:
    """Compose a reply to a merchant/customer message."""
    
    is_auto = detect_auto_reply(merchant_reply)
    is_stop = detect_stop_intent(merchant_reply)
    is_action = detect_action_intent(merchant_reply)
    
    # Count auto-replies in this conversation
    auto_reply_count = sum(1 for t in conversation if t.get("is_auto_reply"))
    
    if is_stop:
        return {
            "action": "end",
            "body": None,
            "cta": "none",
            "rationale": "Merchant indicated they want to stop; gracefully ending conversation.",
        }
    
    if is_auto and auto_reply_count >= 2:
        return {
            "action": "end",
            "body": None,
            "cta": "none",
            "rationale": "Detected 3+ auto-replies; exiting to avoid burning turns on bot-to-bot.",
        }
    
    merchant_name = merchant.get("identity", {}).get("name", "Merchant")
    owner = merchant.get("identity", {}).get("owner_first_name", "")
    languages = merchant.get("identity", {}).get("languages", ["en"])
    
    conv_summary = json.dumps(conversation[-6:])
    
    prompt = f"""
MERCHANT: {merchant_name} ({owner}), languages: {languages}
CATEGORY: {merchant.get('category_slug')} | Voice: {category.get('voice', {}).get('tone')}
TRIGGER KIND: {trigger.get('kind')}
ACTIVE OFFERS: {json.dumps([o for o in merchant.get('offers', []) if o.get('status') == 'active'])}

CONVERSATION SO FAR:
{conv_summary}

MERCHANT'S LATEST REPLY: "{merchant_reply}"

Is auto-reply: {is_auto}
Is stop/no: {is_stop}
Is yes/action intent: {is_action}

Compose the next move.
"""
    
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=400,
        temperature=0,
        system=REPLY_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    
    raw = response.content[0].text.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    
    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            result = json.loads(match.group())
        else:
            result = {"action": "end", "body": None, "cta": "none", "rationale": "Parse error; ending safely."}
    
    # Mark auto-reply in conversation
    if is_auto:
        for turn in conversation:
            if turn.get("msg") == merchant_reply:
                turn["is_auto_reply"] = True
    
    return result


# ─── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/v1/healthz")
async def healthz():
    counts = {"category": 0, "merchant": 0, "customer": 0, "trigger": 0}
    for (scope, _) in contexts:
        if scope in counts:
            counts[scope] += 1
    return {
        "status": "ok",
        "uptime_seconds": int(time.time() - START),
        "contexts_loaded": counts,
    }


@app.get("/v1/metadata")
async def metadata():
    return {
        "team_name": "Vera Enhanced",
        "team_members": ["Solver"],
        "model": "claude-sonnet-4-20250514",
        "approach": (
            "4-context composer: trigger-aware routing → LLM prompt with full merchant/category/trigger/customer context → "
            "post-generation validation. Auto-reply detection, intent transition routing, graceful exit logic."
        ),
        "contact_email": "solver@example.com",
        "version": "1.0.0",
        "submitted_at": datetime.now(timezone.utc).isoformat(),
    }


class CtxBody(BaseModel):
    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str


@app.post("/v1/context")
async def push_context(body: CtxBody):
    valid_scopes = {"category", "merchant", "customer", "trigger"}
    if body.scope not in valid_scopes:
        return JSONResponse(
            status_code=400,
            content={"accepted": False, "reason": "invalid_scope", "details": f"Must be one of {valid_scopes}"},
        )
    
    key = (body.scope, body.context_id)
    cur = contexts.get(key)
    
    if cur and cur["version"] > body.version:
        return JSONResponse(
            status_code=409,
            content={"accepted": False, "reason": "stale_version", "current_version": cur["version"]},
        )
    
    if cur and cur["version"] == body.version:
        # Idempotent — same version is a no-op
        return {
            "accepted": True,
            "ack_id": f"ack_{body.context_id}_v{body.version}_noop",
            "stored_at": datetime.now(timezone.utc).isoformat(),
        }
    
    contexts[key] = {"version": body.version, "payload": body.payload}
    return {
        "accepted": True,
        "ack_id": f"ack_{body.context_id}_v{body.version}",
        "stored_at": datetime.now(timezone.utc).isoformat(),
    }


class TickBody(BaseModel):
    now: str
    available_triggers: list[str] = []


@app.post("/v1/tick")
async def tick(body: TickBody):
    actions = []
    
    for trg_id in body.available_triggers:
        trg = get_ctx("trigger", trg_id)
        if not trg:
            continue
        
        # Check suppression
        sup_key = trg.get("suppression_key", "")
        if sup_key and sup_key in seen_suppression:
            continue
        
        # Check expiry
        expires = trg.get("expires_at")
        if expires:
            try:
                exp_dt = datetime.fromisoformat(expires.replace("Z", "+00:00"))
                now_dt = datetime.fromisoformat(body.now.replace("Z", "+00:00"))
                if now_dt > exp_dt:
                    continue
            except Exception:
                pass
        
        merchant_id = trg.get("merchant_id")
        customer_id = trg.get("customer_id")
        
        if not merchant_id:
            continue
        
        merchant = get_ctx("merchant", merchant_id)
        if not merchant:
            continue
        
        category_slug = merchant.get("category_slug")
        category = get_ctx("category", category_slug)
        if not category:
            continue
        
        customer = get_ctx("customer", customer_id) if customer_id else None
        
        # Compose the message
        try:
            composed = compose_message(category, merchant, trg, customer)
        except Exception as e:
            continue
        
        if not composed.get("body"):
            continue
        
        # Mark suppression
        if sup_key:
            seen_suppression.add(sup_key)
        
        conv_id = f"conv_{merchant_id}_{trg_id}_{uuid.uuid4().hex[:6]}"
        conversations[conv_id] = [
            {
                "from": "vera",
                "msg": composed["body"],
                "ts": body.now,
                "trigger_id": trg_id,
            }
        ]
        
        actions.append({
            "conversation_id": conv_id,
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "send_as": composed.get("send_as", "vera"),
            "trigger_id": trg_id,
            "template_name": f"vera_{trg.get('kind', 'generic')}_v1",
            "template_params": [
                merchant.get("identity", {}).get("name", ""),
                trg.get("kind", ""),
                composed["body"][:50],
            ],
            "body": composed["body"],
            "cta": composed.get("cta", "open_ended"),
            "suppression_key": composed.get("suppression_key", sup_key),
            "rationale": composed.get("rationale", ""),
        })
        
        # Respect the 20 actions/tick cap
        if len(actions) >= 20:
            break
    
    return {"actions": actions}


class ReplyBody(BaseModel):
    conversation_id: str
    merchant_id: Optional[str] = None
    customer_id: Optional[str] = None
    from_role: str
    message: str
    received_at: str
    turn_number: int


@app.post("/v1/reply")
async def reply(body: ReplyBody):
    conv = conversations.setdefault(body.conversation_id, [])
    
    # Record the incoming turn
    is_auto = detect_auto_reply(body.message)
    conv.append({
        "from": body.from_role,
        "msg": body.message,
        "ts": body.received_at,
        "is_auto_reply": is_auto,
    })
    
    # Look up merchant / category / trigger
    merchant = get_ctx("merchant", body.merchant_id) if body.merchant_id else None
    customer = get_ctx("customer", body.customer_id) if body.customer_id else None
    
    # Infer trigger from conversation history
    trigger_id = None
    for turn in conv:
        if turn.get("trigger_id"):
            trigger_id = turn["trigger_id"]
            break
    
    # Find trigger from context store
    trigger = get_ctx("trigger", trigger_id) if trigger_id else None
    if not trigger:
        # Best guess: create a minimal trigger
        trigger = {"kind": "reply_continuation", "suppression_key": f"reply:{body.conversation_id}"}
    
    category_slug = merchant.get("category_slug") if merchant else None
    category = get_ctx("category", category_slug) if category_slug else {}
    
    if not merchant:
        return {"action": "end", "body": None, "cta": "none", "rationale": "No merchant context; cannot compose."}
    
    # Guard: stop after 5 bot turns
    bot_turns = sum(1 for t in conv if t.get("from") == "vera")
    if bot_turns >= 5:
        return {"action": "end", "body": None, "cta": "none", "rationale": "Reached max turns (5); ending gracefully."}
    
    result = compose_reply(
        merchant_reply=body.message,
        conversation=conv,
        merchant=merchant,
        category=category or {},
        trigger=trigger,
        customer=customer,
    )
    
    # Record bot's reply
    if result.get("action") == "send" and result.get("body"):
        # Anti-repetition: don't send the same body twice
        last_vera = next((t["msg"] for t in reversed(conv) if t.get("from") == "vera"), None)
        if last_vera and last_vera.strip() == result["body"].strip():
            result["action"] = "end"
            result["rationale"] = "Would repeat last message; ending instead."
        else:
            conv.append({"from": "vera", "msg": result["body"], "ts": body.received_at})
    
    return result
