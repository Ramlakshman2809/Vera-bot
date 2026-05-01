"""
Generate submission.jsonl for all 30 canonical test pairs.
Reads from the expanded dataset and uses the compose function.
"""
import json
import os
import sys
import re
import anthropic

sys.path.insert(0, os.path.dirname(__file__))

DATASET = "/home/claude/challenge/expanded"
client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))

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
9. Anti-patterns to AVOID: "Flat X% off", multiple CTAs, "AMAZING DEAL!", re-introducing Vera after first message.
10. For customer-facing messages: send_as = "merchant_on_behalf", no medical claims, warm tone.
11. For merchant-facing messages: send_as = "vera".

OUTPUT FORMAT (JSON only, no markdown fences):
{
  "body": "<the WhatsApp message>",
  "cta": "open_ended" | "binary_yes_stop" | "none",
  "send_as": "vera" | "merchant_on_behalf",
  "suppression_key": "<string>",
  "rationale": "<1–2 sentence explanation>"
}"""


def load_json(path):
    with open(path) as f:
        return json.load(f)


def find_file(directory, prefix):
    for fn in os.listdir(directory):
        if fn.startswith(prefix) and fn.endswith(".json"):
            return os.path.join(directory, fn)
    return None


def compose(category, merchant, trigger, customer=None):
    merchant_name = merchant.get("identity", {}).get("name", "Merchant")
    owner = merchant.get("identity", {}).get("owner_first_name", "")
    languages = merchant.get("identity", {}).get("languages", ["en"])
    locality = merchant.get("identity", {}).get("locality", "")
    city = merchant.get("identity", {}).get("city", "")
    category_slug = merchant.get("category_slug", "")
    
    perf = merchant.get("performance", {})
    offers = merchant.get("offers", [])
    active_offers = [o for o in offers if o.get("status") == "active"]
    signals = merchant.get("signals", [])
    review_themes = merchant.get("review_themes", [])
    conv_hist = merchant.get("conversation_history", [])[-3:]
    customer_agg = merchant.get("customer_aggregate", {})
    
    trigger_kind = trigger.get("kind", "")
    trigger_payload = trigger.get("payload", {})
    
    digest = category.get("digest", [])[:3]
    peer_stats = category.get("peer_stats", {})
    voice = category.get("voice", {})
    offer_catalog = category.get("offer_catalog", [])[:5]
    seasonal = category.get("seasonal_beats", [])
    trends = category.get("trend_signals", [])[:2]
    
    uses_hindi = "hi" in languages
    
    parts = [
        f"CATEGORY: {category_slug}",
        f"Voice/tone: {voice.get('tone', 'professional')}. Taboos: {voice.get('taboos', [])}",
        f"Peer benchmarks: {json.dumps(peer_stats)}",
        f"Category offer catalog: {json.dumps(offer_catalog)}",
    ]
    if digest:
        parts.append(f"Latest digest items: {json.dumps(digest)}")
    if seasonal:
        parts.append(f"Seasonal beats: {json.dumps(seasonal)}")
    if trends:
        parts.append(f"Trend signals: {json.dumps(trends)}")
    
    parts += [
        "",
        f"MERCHANT: {merchant_name} ({locality}, {city})",
        f"Owner first name: {owner}",
        f"Languages: {languages} {'— USE Hindi-English code-mix' if uses_hindi else ''}",
        f"Subscription: {json.dumps(merchant.get('subscription', {}))}",
        f"Performance (30d): views={perf.get('views')}, calls={perf.get('calls')}, CTR={perf.get('ctr')}, peer_avg_ctr={peer_stats.get('avg_ctr')}, 7d delta={json.dumps(perf.get('delta_7d', {}))}",
        f"Active offers: {json.dumps(active_offers)}",
        f"Signals: {signals}",
        f"Customer aggregate: {json.dumps(customer_agg)}",
    ]
    if review_themes:
        parts.append(f"Recent review themes: {json.dumps(review_themes)}")
    if conv_hist:
        parts.append(f"Recent Vera conversation: {json.dumps(conv_hist)}")
    
    parts += [
        "",
        f"TRIGGER: kind={trigger_kind}, urgency={trigger.get('urgency')}, source={trigger.get('source')}",
        f"Trigger payload: {json.dumps(trigger_payload)}",
        f"Suppression key: {trigger.get('suppression_key', '')}",
        "",
        "Compose the FIRST outbound message for this trigger.",
    ]
    
    if customer:
        cust_id = customer.get("identity", {})
        cust_rel = customer.get("relationship", {})
        parts += [
            "",
            "CUSTOMER (message goes to this customer on behalf of the merchant):",
            f"Name: {cust_id.get('name')}, Language pref: {cust_id.get('language_pref')}",
            f"State: {customer.get('state')}, Visits: {cust_rel.get('visits_total')}, Last visit: {cust_rel.get('last_visit')}",
            f"Services: {cust_rel.get('services_received', [])}",
            f"Preferences: {json.dumps(customer.get('preferences', {}))}",
            f"Consent: {customer.get('consent', {}).get('scope', [])}",
        ]
    
    prompt = "\n".join(parts)
    
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=600,
        temperature=0,
        system=COMPOSE_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
    )
    
    raw = response.content[0].text.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            return json.loads(match.group())
        return {"body": raw[:400], "cta": "open_ended", "send_as": "vera",
                "suppression_key": trigger.get("suppression_key", "fallback"), "rationale": "Parse error"}


def main():
    test_pairs = load_json(f"{DATASET}/test_pairs.json")["pairs"]
    print(f"Processing {len(test_pairs)} test pairs...")
    
    results = []
    for i, pair in enumerate(test_pairs):
        test_id = pair["test_id"]
        merchant_id = pair["merchant_id"]
        trigger_id = pair["trigger_id"]
        customer_id = pair.get("customer_id")
        
        print(f"  [{i+1}/30] {test_id}: merchant={merchant_id}, trigger={trigger_id}")
        
        # Load merchant
        merchant_file = find_file(f"{DATASET}/merchants", merchant_id)
        if not merchant_file:
            print(f"    WARNING: merchant file not found for {merchant_id}")
            continue
        merchant = load_json(merchant_file)
        
        # Load category
        cat_slug = merchant.get("category_slug", "")
        cat_file = f"{DATASET}/categories/{cat_slug}.json"
        if not os.path.exists(cat_file):
            print(f"    WARNING: category file not found: {cat_file}")
            continue
        category = load_json(cat_file)
        
        # Load trigger
        trigger_file = find_file(f"{DATASET}/triggers", trigger_id)
        if not trigger_file:
            print(f"    WARNING: trigger file not found for {trigger_id}")
            continue
        trigger = load_json(trigger_file)
        
        # Load customer (optional)
        customer = None
        if customer_id:
            cust_file = find_file(f"{DATASET}/customers", customer_id)
            if cust_file:
                customer = load_json(cust_file)
        
        composed = compose(category, merchant, trigger, customer)
        
        row = {
            "test_id": test_id,
            "merchant_id": merchant_id,
            "trigger_id": trigger_id,
            "customer_id": customer_id,
            "body": composed.get("body", ""),
            "cta": composed.get("cta", "open_ended"),
            "send_as": composed.get("send_as", "vera"),
            "suppression_key": composed.get("suppression_key", trigger.get("suppression_key", "")),
            "rationale": composed.get("rationale", ""),
        }
        results.append(row)
        print(f"    → {composed['body'][:100]}...")
    
    # Write JSONL
    out_path = "/home/claude/vera_bot/submission.jsonl"
    with open(out_path, "w") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    
    print(f"\nWrote {len(results)} rows to {out_path}")


if __name__ == "__main__":
    main()
