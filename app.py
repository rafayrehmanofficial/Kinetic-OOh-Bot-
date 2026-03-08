"""
app.py — Kinetic OOH Planning Agent
===============================================================
Setup (run once):
    pip install flask openpyxl pandas google-generativeai

Run:
    python app.py   →   open http://localhost:5000
===============================================================
"""

import os, json, re
from flask import Flask, request, jsonify, render_template
from utils.data_loader import load_all
from utils.planner import (
    filter_assets, get_asset, recommend_price, fmt, occ_label,
    brand_avg, all_avg, last_entry, ctx_why_locations, ctx_why_price,
    client_avg, client_history_summary, last_entry_for_client,
    check_availability, asset_spec_string,
)

app = Flask(__name__)

print("\n📂 Loading data files...")
DATA = load_all()
total_history = sum(len(a["history"]) for a in DATA["assets"].values())
print(f"   ✅ {len(DATA['assets'])} assets | {total_history} historical bookings | "
      f"{len(DATA['cities'])} cities | {len(DATA['brands'])} brands | "
      f"clients: {', '.join(DATA.get('clients', []))}\n")

# ── Gemini API ────────────────────────────────────────────────────
GEMINI_API_KEY = "AIzaSyA68XWqkkzxFf9vYJ0AtsnImyj7NqjpGPc"

MODELS_TO_TRY = [
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-1.5-flash",
    "gemini-1.5-flash-8b",
    "gemini-1.5-pro",
]

_genai_ready   = False
available_models = []

try:
    import google.generativeai as genai
    if GEMINI_API_KEY:
        genai.configure(api_key=GEMINI_API_KEY)
        _genai_ready = True
        try:
            available_models = [
                m.name.replace("models/", "")
                for m in genai.list_models()
                if "generateContent" in m.supported_generation_methods
            ]
            print(f"✅ Gemini ready — {len(available_models)} models available\n")
        except Exception:
            available_models = []
            print("✅ Gemini ready — using default model list\n")
    else:
        print("⚠️  No API key — AI reasoning off\n")
except ImportError:
    print("⚠️  google-generativeai not installed — run: pip install google-generativeai\n")


def call_ai(system, user, max_tokens=1200):
    if not _genai_ready:
        return _rule_based_reply(user)
    prompt = f"{system}\n\n{user}"
    models = (available_models[:2] if available_models else []) + MODELS_TO_TRY
    for model_name in models:
        try:
            model    = genai.GenerativeModel(model_name)
            response = model.generate_content(prompt)
            return response.text.strip()
        except Exception as e:
            print(f"❌ {model_name} failed: {e}")
    return _rule_based_reply(user)


def _rule_based_reply(user_prompt):
    """Structured rule-based reply when Gemini is unavailable — parses DATA CONTEXT directly."""
    lines  = user_prompt.split('\n')
    output = []

    # Extract the DATA CONTEXT block
    in_ctx = False
    ctx_lines = []
    for line in lines:
        if line.startswith("LIVE DATA CONTEXT:"):
            in_ctx = True
            continue
        if line.startswith("CONVERSATION HISTORY:") or line.startswith("USER:"):
            in_ctx = False
        if in_ctx:
            ctx_lines.append(line)

    # Extract user message
    user_msg = ""
    for line in lines:
        if line.startswith("USER:"):
            user_msg = line.replace("USER:", "").strip().lower()

    # ── City occupancy table ──────────────────────────────────────
    if any(w in user_msg for w in ["demand", "occupancy", "busy", "high demand", "occ"]):
        output.append("**📊 City Demand Overview (Pakistan)**\n")
        occ_sorted = sorted(DATA["city_occupancy"].items(), key=lambda x: x[1]["pct"], reverse=True)
        for cn, cd in occ_sorted[:15]:
            bar = "🔴" if cd["pct"] >= 85 else "🟡" if cd["pct"] >= 70 else "🟢"
            avail_n = sum(1 for a in DATA["assets"].values()
                         if a["city"] == cn and a.get("availability_status","").lower() == "available")
            output.append(f"{bar} **{cn}** — {cd['pct']}% ({occ_label(cd['pct'])}) | {cd['locked']}/{cd['total']} locked | {avail_n} available")
        return "\n".join(output)

    # ── Vendor negotiation ────────────────────────────────────────
    if any(w in user_msg for w in ["vendor", "negotiate", "negotiation", "discount"]):
        output.append("**🤝 Vendor Intelligence**\n")
        for vname, vd in DATA["vendors"].items():
            icon   = "🔴" if not vd["can_negotiate"] else "✅"
            stance = "**High demand — unlikely to negotiate**" if not vd["can_negotiate"] else "**Open to negotiation**"
            output.append(f"{icon} **{vname}**")
            output.append(f"  ↳ Occupancy: {vd['occupancy_pct']}% | Locked: {vd['locked']}/{vd['total_assets']} assets")
            output.append(f"  ↳ {stance}")
        return "\n".join(output)

    # ── City-specific asset list ──────────────────────────────────
    city_ctx = [l for l in ctx_lines if l.strip().startswith("CITY:")]
    asset_ctx = [l for l in ctx_lines if l.strip().startswith("[")]

    if city_ctx or asset_ctx:
        for cl in city_ctx:
            output.append(f"**{cl.strip()}**\n")
        if asset_ctx:
            output.append("**Available Assets:**\n")
            for al in asset_ctx:
                al = al.strip()
                # Parse [ID] Location | ... format
                output.append(al)
        if output:
            output.append("\n_Tip: Ask me about availability, pricing, or type an Asset ID to get full details._")
            return "\n".join(output)

    # ── Generic planning prompt ───────────────────────────────────
    avail_count = sum(1 for a in DATA["assets"].values() if a.get("availability_status","").lower() == "available")
    top_cities  = sorted(DATA["city_occupancy"].items(), key=lambda x: x[1]["pct"], reverse=True)[:5]
    high_demand = ", ".join(f"{c} ({d['pct']}%)" for c, d in top_cities)

    output.append("I'm your **Kinetic OOH Planning Agent** for Pakistan. Here's what I can help with:\n")
    output.append(f"📊 **Live Data:** {len(DATA['assets'])} assets | {avail_count} available now | {len(DATA['cities'])} cities")
    output.append(f"🔴 **High Demand Cities:** {high_demand}\n")
    output.append("**What would you like to do?**")
    output.append("- _'Show me available Large assets in Karachi'_ — browse by city")
    output.append("- _'Check asset 72808 availability and price'_ — single asset check")
    output.append("- _'Plan a Dove campaign in Karachi and Lahore'_ — campaign planning")
    output.append("- _'Which vendors can negotiate?'_ — vendor intelligence")
    output.append("- _'Show Digital assets in SEC A in Islamabad'_ — filtered search")
    return "\n".join(output)


# ── Helpers ───────────────────────────────────────────────────────

def availability_info(asset):
    status     = asset.get("availability_status", "Available")
    avail_date = asset.get("available_from", "")
    is_avail   = str(status).strip().lower() == "available"
    return {
        "status":        status,
        "available_from": avail_date,
        "is_available":  is_avail,
        "message": (
            "✅ Available now"
            if is_avail
            else f"🔴 Not Available — will be free from {avail_date}"
        ),
    }


def vendor_negotiation_context(vendor_data):
    occ    = vendor_data.get("occupancy_pct", 0)
    locked = vendor_data.get("locked", 0)
    total  = vendor_data.get("total_assets", 0)
    if occ >= 85:
        stance = "High occupancy — unlikely to negotiate"
    elif occ >= 65:
        stance = "Moderate occupancy — may offer small discount"
    else:
        stance = "Low occupancy — open to negotiation"
    return {
        "occupancy_pct": occ,
        "locked_assets": f"{locked}/{total}",
        "can_negotiate": vendor_data.get("can_negotiate", True),
        "stance":        stance,
    }


# ── AI system prompt ──────────────────────────────────────────────

SYSTEM_PROMPT = """You are Kinetic's senior OOH media planning expert in Pakistan — a complete planning agent.
You have LIVE access to: 825 assets, 54 cities, booking history, vendor occupancy, city demand data.

═══ YOUR CAPABILITIES ═══
1. ASSET SEARCH — Find assets by city, size, type (Static/Digital), SEC class, reach, availability
2. AVAILABILITY CHECK — Tell if asset is free now or when it becomes available
3. PRICING INTELLIGENCE — Cross-reference client history + city demand + vendor occupancy for PKR recommendation
4. CAMPAIGN PLANNING — Build multi-city media plans with reach/GRP estimates and total budget
5. VENDOR INTELLIGENCE — Which vendors negotiate, their occupancy %, asset count
6. MARKET ANALYSIS — City demand levels, occupancy trends, best value assets
7. CLIENT HISTORY — What Unilever (or any client) paid on specific assets, brand-wise breakdown

═══ RESPONSE RULES ═══
- ALWAYS use the real asset IDs, locations, and prices from the DATA CONTEXT — never make them up
- Format all amounts as PKR X,XXX,XXX with commas
- For CITY queries: show asset table with ID, location, size, type, reach, recommended price, availability
- For CAMPAIGN queries: show selected assets per city, total reach, total budget estimate
- For VENDOR queries: show occupancy %, negotiation stance, locked/total assets
- For PLANNING queries: ask the user for brand name, target cities, campaign duration, size preference if not given
- For AVAILABILITY: show ✅ Available Now or 🔴 Not Available + date free
- For PRICING: show last client rate, market average, and recommended PKR with adjustment factors

═══ OUTPUT FORMAT (for asset lists) ═══
Use this table format for multiple assets:
**[Asset ID] Location**
📐 Size | 🖼️ Type | SEC Class | Reach: X,XXX | Recommended: PKR X,XXX
✅/🔴 Availability | Vendor (X% occ)

═══ PRICING LOGIC ═══
Base = client history avg (if exists) → market avg → listed rate
Then apply: city occupancy >85% = +10%, >70% = +5% | vendor occ >85% = +8%, >70% = +4%
Floor = listed rate. Always round to nearest PKR 25,000.

Be concise, data-driven, professional. Reference actual numbers from the DATA CONTEXT."""


# ── State machine constants ───────────────────────────────────────
#
# States stored in session["state"]:
#   (none)             → normal AI flow
#   "awaiting_asset_id" → asked user to provide Asset ID
#   "awaiting_confirm"  → showed asset card, waiting yes/no
#   "awaiting_brand"    → asset confirmed, asking which client for pricing

AVAIL_KEYWORDS = ["available", "availability", "free", "booked", "when can", "is it free"]
PRICE_KEYWORDS = ["rate", "price", "rental", "cost", "how much", "pkr", "quote"]
YES_WORDS      = ["yes", "yeah", "yep", "yup", "correct", "right", "confirm",
                  "that's it", "thats it", "sure", "ok", "okay", "haan", "ji"]
NO_WORDS       = ["no", "nope", "wrong", "incorrect", "not that", "different",
                  "nahi", "na", "nahin"]

# Phrases that indicate the user is BROWSING (general search), not asking about a specific asset.
# These should go to the planning flow, NOT the asset-ID state machine.
BROWSE_KEYWORDS = [
    "show me", "show all", "find me", "list", "any ", "are there", "what assets",
    "which assets", "browse", "search", "assets in", "assets available", "assets in",
    "digital assets", "static assets", "large assets", "medium assets", "small assets",
    "sec a", "sec b", "sec c", "premium", "top assets", "best assets",
    "all assets", "available assets", "assets for", "sites in", "billboards in",
    "karachi assets", "lahore assets", "islamabad assets",
]

def _is_browse_query(msg):
    """Returns True if the query is a general browse/search, not about a specific asset."""
    ml = msg.lower()
    # If it mentions a city name, it's a browse query
    for city in DATA.get("cities", []):
        if city.lower() in ml and any(w in ml for w in ["asset", "site", "billboard", "available", "show", "list", "find"]):
            return True
    # If it contains browse keywords
    if any(k in ml for k in BROWSE_KEYWORDS):
        return True
    # If it asks about a type/category without a specific ID
    if any(w in ml for w in ["digital", "static", "large", "medium", "small", "sec"]) and "asset" in ml:
        return True
    return False

def _is_avail_intent(msg):
    return any(k in msg.lower() for k in AVAIL_KEYWORDS)

def _is_price_intent(msg):
    return any(k in msg.lower() for k in PRICE_KEYWORDS)

def _is_specific_asset_query(msg):
    """Returns True only when the user is asking about a SPECIFIC single asset — triggers state machine."""
    ml  = msg.lower()
    aid = _extract_asset_id(msg)
    # Has an asset ID → definitely specific
    if aid:
        return True
    # Phrases that imply a specific asset
    specific_phrases = [
        "this asset", "that asset", "the asset", "asset id", "asset number",
        "check asset", "tell me about asset", "availability of asset",
        "rate of asset", "price of asset", "when is it free", "is it available",
        "is it booked",
    ]
    if any(p in ml for p in specific_phrases):
        return True
    # Asking about a named location ("availability of CMH Chowk") — still specific
    if (_is_avail_intent(msg) or _is_price_intent(msg)) and not _is_browse_query(msg):
        # But only if the message is SHORT (single asset queries are usually concise)
        if len(msg.split()) <= 12:
            return True
    return False

def _combined_intent(msg):
    a = _is_avail_intent(msg)
    p = _is_price_intent(msg)
    if a and p: return "availability_and_pricing"
    if a:       return "availability"
    if p:       return "pricing"
    return None

def _extract_asset_id(text):
    m = re.search(r'\b(\d{4,6})\b', text)
    if m:
        aid = m.group(1)
        if get_asset(DATA, aid):
            return aid
    return None

def _detect_client(text):
    tl = text.lower()
    for c in DATA.get("clients", []):
        if c.lower() in tl:
            return c
    return None

def _asset_confirm_card(a):
    spec  = asset_spec_string(a)
    lines = [
        f"📍 **Asset ID:** {a['asset_id']}",
        f"📌 **Location:** {a['location']}",
        f"🏙️ **City:** {a['city']}",
        f"📐 **Size:** {a['size']}",
    ]
    if spec:
        lines.append(f"🖼️ **Spec:** {spec}")
    lines.append("")
    lines.append("Is this the asset you're asking about? Reply **Yes** to proceed or **No** to enter a different ID.")
    return "\n".join(lines)

def _brand_question(a, clients):
    client_list = " / ".join(clients) if clients else "e.g. Unilever, P&G"
    return (
        f"✅ Got it! Asset **{a['asset_id']} — {a['location']}** confirmed.\n\n"
        f"Before I give you pricing, which **client** are you asking rates for?\n"
        f"Known clients in booking history: **{client_list}**\n\n"
        f"_(Type a client name — if no history exists, I'll use market average pricing)_"
    )

def _full_response(a, intent, client=""):
    avail  = availability_info(a)
    vendor = DATA["vendors"].get(a.get("vendor", ""), {})
    vneg   = vendor_negotiation_context(vendor)
    cocc   = DATA["city_occupancy"].get(a.get("city", ""), {})
    spec   = asset_spec_string(a)

    lines = [f"**Asset {a['asset_id']} — {a['location']}**\n"]
    if spec:
        lines.append(f"🖼️ **Spec:** {spec}")
    lines.append(f"📊 **Monthly Reach:** {a.get('reach',0):,}  |  **Weekly GRP:** {a.get('grp',0)}")
    lines.append("")
    lines.append(f"**Availability:** {avail['message']}")
    if not avail["is_available"]:
        lines.append(f"  ↳ Will be free from **{avail['available_from']}**")
    lines.append("")

    if intent in ("pricing", "availability_and_pricing"):
        pr = recommend_price(DATA, a, "", client)
        lb = pr.get("last_booking")

        lines.append(f"**Vendor:** {a.get('vendor', 'N/A')}")
        lines.append(f"  ↳ Occupancy: **{vneg['occupancy_pct']}%** — {vneg['stance']}")
        lines.append(f"  ↳ Locked Assets: {vneg['locked_assets']}")
        lines.append("")
        lines.append(f"**City ({a['city']}) Demand:** {cocc.get('pct',0)}% — {occ_label(cocc.get('pct',0))}")
        lines.append("")

        if client:
            ch = client_history_summary(a, client)
            if ch:
                lb_c = ch["last_booking"]
                lines.append(f"**{client} Booking History on this asset:**")
                lines.append(f"  ↳ Total bookings by {client}: **{ch['total_bookings']}**")
                lines.append(f"  ↳ Last booked by **{lb_c.get('brand','')}** — paid **PKR {lb_c.get('rate',0):,}** on {lb_c.get('end','')}")
                lines.append(f"  ↳ {client} average rate: **PKR {ch['avg_rate']:,}**")
                lines.append(f"  ↳ Rate range: PKR {ch['min_rate']:,} — PKR {ch['max_rate']:,}")
            else:
                lines.append(f"**{client} History:** No previous bookings found for {client} on this asset.")
                lines.append(f"  ↳ Using market average for pricing.")
            lines.append("")
        elif lb:
            lines.append(f"**Last Market Booking:** {lb.get('client','')} / {lb.get('brand','N/A')} paid **PKR {lb.get('rate',0):,}** on {lb.get('end','')}")
            lines.append("")

        lines.append(f"**Market Average (all clients):** PKR {all_avg(a):,}")
        lines.append(f"**Listed Rate (14d):** PKR {a.get('listed',0):,}")
        lines.append(f"**Pricing basis:** _{pr['base_src']}_")
        lines.append("")
        lines.append(f"**✅ Recommended Rental for {client or 'this booking'}:** **PKR {pr['price']:,}**")
        for f_ in pr["factors"]:
            lines.append(f"  ↳ {f_}")

    return "\n".join(lines)


# ── Chat endpoint ─────────────────────────────────────────────────

def _extract_budget(text):
    """Extract PKR budget from message. Returns integer or None."""
    import re
    t = text.lower().replace(",", "").replace("pkr", "").replace("rs", "")
    patterns = [
        (r'([\d.]+)\s*crore',   1e7),
        (r'([\d.]+)\s*cr\b',    1e7),
        (r'([\d.]+)\s*million', 1e6),
        (r'([\d.]+)\s*mn\b',    1e6),
        (r'([\d.]+)\s*m\b',     1e6),
        (r'([\d.]+)\s*lakh',    1e5),
        (r'([\d.]+)\s*lac',     1e5),
        (r'([\d.]+)\s*k\b',     1e3),
        (r'\b(\d{6,9})\b',      1),
    ]
    for pattern, multiplier in patterns:
        m = re.search(pattern, t)
        if m:
            val = float(m.group(1)) * multiplier
            if val >= 100_000:
                return int(val)
    return None


def _build_budget_plan(cities, budget, sizes=None, asset_type=None,
                        sec_class=None, brand="", client=""):
    """
    Select the best available assets across given cities that fit within budget.
    Strategy: sort by reach/price efficiency, pick greedily until budget exhausted.
    Split budget proportionally across cities by available inventory.
    """
    # Gather all matching available assets per city
    city_pools = {}
    for city in cities:
        pool = filter_assets(
            DATA, city=city, sizes=sizes,
            asset_type=asset_type, sec_class=sec_class, limit=50
        )
        pool = [a for a in pool if a.get("availability_status","").lower() == "available"]
        # Sort by reach desc (most eyeballs first)
        pool.sort(key=lambda x: x.get("reach", 0), reverse=True)
        city_pools[city] = pool

    # Total inventory across cities (weight budget allocation)
    total_inv = sum(len(p) for p in city_pools.values()) or 1
    remaining = budget
    plan_by_city = {}
    total_cost   = 0
    total_reach  = 0
    dropped      = 0

    for city in cities:
        pool = city_pools.get(city, [])
        if not pool:
            plan_by_city[city] = []
            continue

        # Allocate proportional slice of budget to this city
        city_share = int(budget * (len(pool) / total_inv))
        city_budget = max(city_share, int(budget * 0.2))  # at least 20% per city
        city_budget = min(city_budget, remaining)

        selected   = []
        city_spent = 0

        for a in pool:
            pr = recommend_price(DATA, a, brand, client)
            price = pr["price"]
            if city_spent + price <= city_budget:
                vendor = DATA["vendors"].get(a.get("vendor",""), {})
                spec   = asset_spec_string(a)
                selected.append({
                    "asset_id":   a["asset_id"],
                    "location":   a["location"],
                    "city":       a["city"],
                    "size":       a["size"],
                    "spec":       spec,
                    "reach":      a.get("reach", 0),
                    "grp":        a.get("grp", 0),
                    "vendor":     a.get("vendor", ""),
                    "vendor_occ": vendor.get("occupancy_pct", 0),
                    "recommended":price,
                    "listed":     a.get("listed", 0),
                })
                city_spent += price
            else:
                dropped += 1

        plan_by_city[city] = selected
        total_cost  += city_spent
        total_reach += sum(s["reach"] for s in selected)
        remaining   -= city_spent

    return {
        "by_city":        plan_by_city,
        "total_cost":     total_cost,
        "total_reach":    total_reach,
        "total_count":    sum(len(v) for v in plan_by_city.values()),
        "budget_remaining": budget - total_cost,
        "dropped":        dropped,
    }



@app.route("/api/chat", methods=["POST"])
def api_chat():
    body         = request.json or {}
    user_message = body.get("message", "").strip()
    history      = body.get("history", [])
    session_data = body.get("session", {})
    msg_lower    = user_message.lower()
    new_session  = dict(session_data)

    # ══ STATE: awaiting_brand ══════════════════════════════════════
    if session_data.get("state") == "awaiting_brand":
        pending_id     = session_data.get("pending_asset_id")
        pending_intent = session_data.get("pending_intent", "pricing")
        a              = get_asset(DATA, pending_id)
        if not a:
            new_session.pop("state", None)
            return jsonify({"reply": f"⚠️ Asset {pending_id} not found. Please start again.", "session": new_session})

        client = _detect_client(user_message) or user_message.strip().title()
        new_session.pop("state", None)
        new_session.pop("pending_asset_id", None)
        new_session.pop("pending_intent", None)
        new_session["last_client"] = client

        return jsonify({"reply": _full_response(a, pending_intent, client=client),
                        "session": new_session, "confirmed_asset": pending_id})

    # ══ STATE: awaiting_confirm ════════════════════════════════════
    if session_data.get("state") == "awaiting_confirm":
        pending_id     = session_data.get("pending_asset_id")
        pending_intent = session_data.get("pending_intent", "availability")
        a              = get_asset(DATA, pending_id)

        if any(w in msg_lower for w in YES_WORDS):
            if not a:
                new_session.pop("state", None)
                return jsonify({"reply": f"⚠️ Asset {pending_id} not found.", "session": new_session})
            if pending_intent in ("pricing", "availability_and_pricing"):
                new_session["state"]            = "awaiting_brand"
                new_session["pending_asset_id"] = pending_id
                new_session["pending_intent"]   = pending_intent
                return jsonify({"reply": _brand_question(a, DATA.get("clients", [])),
                                "session": new_session})
            else:
                new_session.pop("state", None)
                new_session.pop("pending_asset_id", None)
                new_session.pop("pending_intent", None)
                return jsonify({"reply": _full_response(a, pending_intent, client=""),
                                "session": new_session, "confirmed_asset": pending_id})

        elif any(w in msg_lower for w in NO_WORDS):
            new_session["state"]          = "awaiting_asset_id"
            new_session["pending_intent"] = pending_intent
            new_session.pop("pending_asset_id", None)
            return jsonify({"reply": "No problem! Please provide the correct **Asset ID**.",
                            "session": new_session})
        else:
            card = _asset_confirm_card(a) if a else f"Asset {pending_id}"
            return jsonify({"reply": f"I need a clear Yes or No.\n\n{card}", "session": session_data})

    # ══ STATE: awaiting_asset_id ═══════════════════════════════════
    if session_data.get("state") == "awaiting_asset_id":
        pending_intent = session_data.get("pending_intent", "availability")
        aid = _extract_asset_id(user_message)
        if aid:
            a = get_asset(DATA, aid)
            new_session["state"]            = "awaiting_confirm"
            new_session["pending_asset_id"] = aid
            new_session["pending_intent"]   = pending_intent
            return jsonify({"reply": f"Let me confirm the asset first.\n\n{_asset_confirm_card(a)}",
                            "session": new_session})
        else:
            return jsonify({
                "reply": ("I couldn't find a valid Asset ID.\n\n"
                          "Please share the **numeric Asset ID** (4–6 digits), e.g. `72808`."),
                "session": session_data
            })

    # ══ NORMAL FLOW ════════════════════════════════════════════════
    intent = _combined_intent(user_message)
    aid    = _extract_asset_id(user_message)

    # Only trigger the asset-ID state machine for SPECIFIC asset queries.
    # General browse queries ("show me digital assets", "available in Karachi") go to planning flow.
    if intent in ("availability", "availability_and_pricing", "pricing") and _is_specific_asset_query(user_message):
        if aid:
            a = get_asset(DATA, aid)
            new_session["state"]                = "awaiting_confirm"
            new_session["pending_asset_id"]     = aid
            new_session["pending_intent"]       = intent
            new_session["pending_original_msg"] = user_message
            return jsonify({"reply": f"Before I proceed, let me confirm the asset.\n\n{_asset_confirm_card(a)}",
                            "session": new_session})
        else:
            new_session["state"]                = "awaiting_asset_id"
            new_session["pending_intent"]       = intent
            new_session["pending_original_msg"] = user_message
            return jsonify({
                "reply": ("Sure! I need the **Asset ID** first.\n\n"
                          "Please share the **numeric Asset ID** (4–6 digits). "
                          "You can find it in the asset list or use the sidebar checker."),
                "session": new_session
            })

    # ── General AI / Planning flow ──────────────────────────────────
    detected_city = None
    for city in DATA["cities"]:
        if city.lower() in msg_lower:
            detected_city = city
            break

    detected_cities = [c for c in DATA["cities"] if c.lower() in msg_lower]
    detected_client = _detect_client(user_message)
    detected_brand  = ""
    for b in DATA.get("brands", []):
        if b.lower() in msg_lower:
            detected_brand = b
            break

    # ── Size / type / sec filters ─────────────────────────────────
    size_filter = []
    if "large"  in msg_lower: size_filter.append("Large")
    if "medium" in msg_lower: size_filter.append("Medium")
    if "small"  in msg_lower: size_filter.append("Small")

    type_filter = ""
    if "digital" in msg_lower: type_filter = "Digital"
    if "static"  in msg_lower: type_filter = "Static"

    sec_filter = ""
    for cls in ["A/B", "B/C", "C/D", "A", "B", "C"]:
        if f"sec {cls.lower()}" in msg_lower or f"sec-{cls.lower()}" in msg_lower:
            sec_filter = cls
            break

    is_premium    = any(w in msg_lower for w in ["premium","best","top","prime","high reach"])
    want_avail    = any(w in msg_lower for w in ["available","free","avail"])
    want_vendor   = any(w in msg_lower for w in ["vendor","negotiate","negotiation","discount"])
    want_city_occ = any(w in msg_lower for w in ["demand","occupancy","occ","busy","locked"])
    want_plan     = any(w in msg_lower for w in ["plan","campaign","planning","recommend","build","create"])

    # ── Budget extraction ─────────────────────────────────────────
    budget = _extract_budget(user_message)

    # ── Context builder ───────────────────────────────────────────
    ctx_parts = []
    ctx_parts.append(f"TODAY: {len(DATA['assets'])} assets | {len(DATA['cities'])} cities | Clients: {', '.join(DATA.get('clients', []))}")

    # ── Vendor table ──────────────────────────────────────────────
    if want_vendor:
        ctx_parts.append("VENDORS:")
        for vname, vd in DATA["vendors"].items():
            stance = "OPEN to negotiate" if vd["can_negotiate"] else "UNLIKELY to negotiate"
            ctx_parts.append(f"  {vname}: {vd['occupancy_pct']}% occ | {vd['locked']}/{vd['total_assets']} locked | {stance}")

    # ── City occupancy table ──────────────────────────────────────
    if want_city_occ or (not detected_cities and not aid and not want_plan):
        occ_sorted = sorted(DATA["city_occupancy"].items(), key=lambda x: x[1]["pct"], reverse=True)
        ctx_parts.append("CITY OCCUPANCY:")
        for cn, cd in occ_sorted[:15]:
            avail_n = sum(1 for a in DATA["assets"].values()
                         if a["city"] == cn and a.get("availability_status","").lower() == "available")
            ctx_parts.append(f"  {cn}: {cd['pct']}% ({occ_label(cd['pct'])}) | {avail_n} available")

    # ══ BUDGET-AWARE CAMPAIGN PLAN ════════════════════════════════
    if want_plan and detected_cities and budget:
        plan = _build_budget_plan(
            cities=detected_cities,
            budget=budget,
            sizes=size_filter or (["Large","Medium"] if not is_premium else ["Large"]),
            asset_type=type_filter or None,
            sec_class=sec_filter or None,
            brand=detected_brand,
            client=detected_client or "",
        )
        ctx_parts.append(f"\nBUDGET: PKR {budget:,} | Cities: {', '.join(detected_cities)}")
        ctx_parts.append(f"FILTERS: Size={size_filter or 'Any'} | Type={type_filter or 'Any'} | SEC={sec_filter or 'Any'}")
        ctx_parts.append(f"\nCAMPAIGN PLAN (budget-constrained, available assets only):")
        ctx_parts.append(f"Total selected: {plan['total_count']} assets | Total cost: PKR {plan['total_cost']:,} | Total reach: {plan['total_reach']:,} | Budget remaining: PKR {plan['budget_remaining']:,}")
        for city_name, city_assets in plan["by_city"].items():
            cocc = DATA["city_occupancy"].get(city_name, {})
            city_cost  = sum(a["recommended"] for a in city_assets)
            city_reach = sum(a["reach"] for a in city_assets)
            ctx_parts.append(f"\n  {city_name} ({len(city_assets)} assets | PKR {city_cost:,} | Reach: {city_reach:,} | City occ: {cocc.get('pct',0)}%):")
            for a in city_assets:
                ctx_parts.append(
                    f"    [{a['asset_id']}] {a['location']} | {a['size']} | {a['spec']} | "
                    f"Reach: {a['reach']:,} | Recommended: PKR {a['recommended']:,} | "
                    f"✅ Available Now | Vendor: {a['vendor']} ({a['vendor_occ']}% occ)"
                )
        if plan["dropped"]:
            ctx_parts.append(f"\n  NOTE: {plan['dropped']} high-priority assets were excluded — would exceed budget.")
        ctx_parts.append("\nINSTRUCTION: Present ONLY the assets listed above. Do NOT add assets not in this list. Show total cost, total reach, and budget remaining.")

    # ══ CITY BROWSE (no budget) ═══════════════════════════════════
    elif detected_cities:
        cities_to_show = detected_cities[:3]
        for city_name in cities_to_show:
            sz = size_filter if size_filter else (["Large"] if is_premium else None)
            all_city = filter_assets(DATA, city=city_name, sizes=sz,
                                     asset_type=type_filter or None,
                                     sec_class=sec_filter or None, limit=20)
            avail    = [a for a in all_city if a.get("availability_status","").lower() == "available"]
            show     = avail if (want_avail or is_premium) else all_city
            cocc     = DATA["city_occupancy"].get(city_name, {})
            ctx_parts.append(f"\nCITY: {city_name} | {cocc.get('pct',0)}% occ | {len(avail)}/{len(all_city)} available")
            for a in show[:8]:
                vendor = DATA["vendors"].get(a.get("vendor",""), {})
                spec   = asset_spec_string(a)
                avail_a = availability_info(a)
                pr     = recommend_price(DATA, a, detected_brand, detected_client or "")
                ch_str = ""
                if detected_client:
                    ch = client_history_summary(a, detected_client)
                    if ch:
                        ch_str = f" | {detected_client} avg PKR {ch['avg_rate']:,}"
                ctx_parts.append(
                    f"  [{a['asset_id']}] {a['location']} | {a['size']} | {spec} | "
                    f"Reach: {a.get('reach',0):,} | Recommended: PKR {pr['price']:,} | "
                    f"{avail_a['message']} | Vendor: {a.get('vendor','')} ({vendor.get('occupancy_pct',0)}% occ)"
                    + ch_str
                )

    # ══ SINGLE ASSET ═════════════════════════════════════════════
    elif aid and not detected_cities:
        a = get_asset(DATA, aid)
        if a:
            avail  = availability_info(a)
            vendor = DATA["vendors"].get(a.get("vendor",""), {})
            vneg   = vendor_negotiation_context(vendor)
            cocc   = DATA["city_occupancy"].get(a.get("city",""), {})
            lb     = last_entry(a)
            spec   = asset_spec_string(a)
            pr     = recommend_price(DATA, a, detected_brand, detected_client or "")
            ctx_parts.append(
                f"ASSET {a['asset_id']}: {a['location']} | {a['city']} | {a['size']} | {spec}\n"
                f"Reach: {a.get('reach',0):,} | GRP: {a.get('grp',0)}\n"
                f"Vendor: {a.get('vendor','')} ({vneg['occupancy_pct']}% occ) | {vneg['stance']}\n"
                f"City occ: {cocc.get('pct',0)}% | {avail['message']}\n"
                f"Listed: PKR {a.get('listed',0):,} | Recommended: PKR {pr['price']:,}\n"
                f"Last: {lb.get('client','') if lb else ''}/{lb.get('brand','') if lb else ''} PKR {lb.get('rate',0):,}"
            )

    # ══ BRAND HISTORY ════════════════════════════════════════════
    if detected_client or detected_brand:
        kw = detected_client or detected_brand
        booked = []
        for a in DATA["assets"].values():
            hist = [h for h in a.get("history",[])
                    if kw.lower() in h.get("client","").lower() or kw.lower() in h.get("brand","").lower()]
            if hist:
                lb = sorted(hist, key=lambda x: x.get("end",""), reverse=True)[0]
                booked.append((a, lb))
        booked.sort(key=lambda x: x[1].get("end",""), reverse=True)
        if booked:
            ctx_parts.append(f"\n{kw.upper()} RECENT BOOKINGS:")
            for a, lb in booked[:6]:
                ctx_parts.append(f"  [{a['asset_id']}] {a['location']} | {a['city']} | {lb.get('brand','')} paid PKR {lb.get('rate',0):,} on {lb.get('end','')} | Now: {a.get('availability_status','')}")

    # ══ PLAN (no budget or no cities yet) ════════════════════════
    if want_plan and (not detected_cities or not budget):
        top = [a for a in DATA["assets"].values() if a.get("availability_status","").lower() == "available"]
        if is_premium or size_filter:
            sz = size_filter or ["Large"]
            top = [a for a in top if a.get("size") in sz]
        top.sort(key=lambda x: x.get("reach",0), reverse=True)
        ctx_parts.append("\nTOP AVAILABLE ASSETS (for planning reference):")
        for a in top[:8]:
            cocc = DATA["city_occupancy"].get(a["city"],{})
            spec = asset_spec_string(a)
            pr   = recommend_price(DATA, a, detected_brand, detected_client or "")
            ctx_parts.append(f"  [{a['asset_id']}] {a['location']} | {a['city']} | {a['size']} | {spec} | Reach: {a.get('reach',0):,} | PKR {pr['price']:,}")
        if not budget and detected_cities:
            ctx_parts.append("\nNOTE: User has not provided a budget. Ask for: budget amount, campaign duration (14/30 days).")
        elif not detected_cities:
            ctx_parts.append("\nNOTE: User has not specified target cities. Ask for: target cities, budget, duration.")

    if len(user_message.split()) < 5 and not aid and not detected_cities and not want_vendor and not want_city_occ:
        ctx_parts.append("\nNOTE: Vague query. Ask for: brand, target cities, budget, duration, size, type, SEC class.")

    # ── Send to AI ────────────────────────────────────────────────
    conv = ""
    for h in history[-8:]:
        conv += f"\n{h.get('role','user').upper()}: {h.get('content','')}"

    ai_reply = call_ai(
        SYSTEM_PROMPT,
        f"LIVE DATA CONTEXT:\n{chr(10).join(ctx_parts)}\n\nCONVERSATION HISTORY:{conv}\n\nUSER: {user_message}\n\nASSISTANT:"
    )

    return jsonify({"reply": ai_reply, "detected_city": detected_city,
                    "detected_asset": aid, "session": new_session})
# ── Standard routes ───────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/meta")
def api_meta():
    badges = {}
    for city, d in DATA["city_occupancy"].items():
        badges[city] = {"pct": d["pct"], "label": occ_label(d["pct"]),
                        "total": d["total"], "locked": d["locked"]}
    return jsonify({
        "asset_count": len(DATA["assets"]),
        "city_count":  len(DATA["cities"]),
        "cities":      DATA["cities"],
        "brands":      DATA["brands"],
        "clients":     DATA.get("clients", []),
        "city_badges": badges,
    })


@app.route("/api/recommend", methods=["POST"])
def api_recommend():
    body           = request.json or {}
    cities         = body.get("cities", [])
    sizes          = body.get("sizes", ["Large", "Medium"])
    brand          = body.get("brand", "")
    available_only = body.get("available_only", False)
    rows = []
    for city in cities:
        assets = filter_assets(DATA, city=city, sizes=sizes, limit=10)
        for a in assets:
            avail = availability_info(a)
            if available_only and not avail["is_available"]:
                continue
            vendor = DATA["vendors"].get(a.get("vendor", ""), {})
            cocc   = DATA["city_occupancy"].get(city, {})
            kw     = brand.split()[0] if brand else ""
            ba     = brand_avg(a, kw) if kw else None
            lb     = last_entry(a, kw) if kw else last_entry(a)
            rows.append({
                "asset_id":            a["asset_id"],
                "location":            a["location"],
                "city":                a["city"],
                "size":                a["size"],
                "asset_type":          a.get("asset_type", ""),
                "width_ft":            a.get("width_ft", 0),
                "height_ft":           a.get("height_ft", 0),
                "sec_class":           a.get("sec_class", ""),
                "reach":               a.get("reach", 0),
                "grp":                 a.get("grp", 0),
                "vendor":              a.get("vendor", ""),
                "vendor_occ":          vendor.get("occupancy_pct", 0),
                "city_occ_pct":        cocc.get("pct", 0),
                "city_occ_label":      occ_label(cocc.get("pct", 0)),
                "brand_avg":           fmt(ba),
                "last_campaign":       lb.get("campaign", "") if lb else "",
                "last_price":          fmt(lb.get("rate")) if lb else "—",
                "last_date":           lb.get("end", "") if lb else "",
                "bookings":            len(a.get("history", [])),
                "availability_status": avail["status"],
                "available_from":      avail["available_from"],
                "availability_msg":    avail["message"],
            })
    return jsonify({"assets": rows})


@app.route("/api/availability/<asset_id>")
def api_availability(asset_id):
    a = get_asset(DATA, asset_id)
    if not a:
        return jsonify({"error": f"Asset {asset_id} not found"}), 404
    avail       = availability_info(a)
    vendor_name = a.get("vendor", "")
    vendor      = DATA["vendors"].get(vendor_name, {})
    vneg        = vendor_negotiation_context(vendor)
    cocc        = DATA["city_occupancy"].get(a.get("city", ""), {})
    lb          = last_entry(a)
    pr          = recommend_price(DATA, a, "")
    return jsonify({
        "asset_id":            a["asset_id"],
        "location":            a["location"],
        "city":                a["city"],
        "size":                a["size"],
        "asset_type":          a.get("asset_type", ""),
        "width_ft":            a.get("width_ft", 0),
        "height_ft":           a.get("height_ft", 0),
        "sec_class":           a.get("sec_class", ""),
        "availability_status": avail["status"],
        "available_from":      avail["available_from"],
        "is_available":        avail["is_available"],
        "availability_message":avail["message"],
        "vendor":              vendor_name,
        "vendor_occupancy":    vneg["occupancy_pct"],
        "vendor_locked":       vneg["locked_assets"],
        "vendor_stance":       vneg["stance"],
        "can_negotiate":       vneg["can_negotiate"],
        "city_occ_pct":        cocc.get("pct", 0),
        "city_occ_label":      occ_label(cocc.get("pct", 0)),
        "last_booking_client": lb.get("client", "") if lb else "",
        "last_booking_brand":  lb.get("brand", "") if lb else "",
        "last_booking_rate":   fmt(lb.get("rate")) if lb else "—",
        "last_booking_date":   lb.get("end", "") if lb else "",
        "all_time_avg":        fmt(all_avg(a)),
        "listed_rate":         fmt(a.get("listed", 0)),
        "recommended_rate":    pr["fmt_price"],
        "recommended_n":       pr["price"],
        "price_factors":       pr["factors"],
    })


@app.route("/api/asset/<asset_id>")
def api_asset(asset_id):
    a = get_asset(DATA, asset_id)
    if not a:
        return jsonify({"error": f"Asset {asset_id} not found"}), 404
    vendor = DATA["vendors"].get(a.get("vendor", ""), {})
    cocc   = DATA["city_occupancy"].get(a.get("city", ""), {})
    avail  = availability_info(a)
    vneg   = vendor_negotiation_context(vendor)
    return jsonify({
        "asset_id":            a["asset_id"],
        "location":            a["location"],
        "city":                a["city"],
        "size":                a["size"],
        "asset_type":          a.get("asset_type", ""),
        "width_ft":            a.get("width_ft", 0),
        "height_ft":           a.get("height_ft", 0),
        "sec_class":           a.get("sec_class", ""),
        "vendor":              a.get("vendor", ""),
        "reach":               a.get("reach", 0),
        "grp":                 a.get("grp", 0),
        "listed":              fmt(a.get("listed", 0)),
        "vendor_occ":          vendor.get("occupancy_pct", 0),
        "vendor_locked":       f"{vendor.get('locked','?')}/{vendor.get('total_assets','?')}",
        "vendor_stance":       vneg["stance"],
        "city_occ":            cocc.get("pct", 0),
        "all_avg":             fmt(all_avg(a)),
        "history":             a.get("history", []),
        "availability_status": avail["status"],
        "available_from":      avail["available_from"],
        "availability_message":avail["message"],
    })


@app.route("/api/city-assets")
def api_city_assets():
    city   = request.args.get("city", "")
    assets = filter_assets(DATA, city=city)
    rows   = []
    for a in assets:
        vendor = DATA["vendors"].get(a.get("vendor", ""), {})
        lb     = last_entry(a)
        avail  = availability_info(a)
        rows.append({
            "asset_id":            a["asset_id"],
            "location":            a["location"],
            "size":                a["size"],
            "asset_type":          a.get("asset_type", ""),
            "sec_class":           a.get("sec_class", ""),
            "reach":               a.get("reach", 0),
            "grp":                 a.get("grp", 0),
            "vendor":              a.get("vendor", ""),
            "vendor_occ":          vendor.get("occupancy_pct", 0),
            "listed":              fmt(a.get("listed", 0)),
            "last_client":         lb.get("client", "") if lb else "",
            "last_brand":          lb.get("brand", "") if lb else "",
            "last_price":          fmt(lb.get("rate")) if lb else "—",
            "last_date":           lb.get("end", "") if lb else "",
            "bookings":            len(a.get("history", [])),
            "availability_status": avail["status"],
            "available_from":      avail["available_from"],
            "availability_msg":    avail["message"],
        })
    cocc        = DATA["city_occupancy"].get(city, {})
    avail_count = sum(1 for r in rows if r["availability_status"] == "Available")
    return jsonify({
        "city": city, "total": len(rows), "available_count": avail_count,
        "occ_pct": cocc.get("pct", 0), "occ_locked": cocc.get("locked", 0),
        "occ_total": cocc.get("total", 0), "assets": rows,
    })


@app.route("/api/compare", methods=["POST"])
def api_compare():
    body   = request.json or {}
    ids    = body.get("asset_ids", [])
    assets = [get_asset(DATA, i) for i in ids if get_asset(DATA, i)]
    rows   = []
    for a in assets:
        vendor = DATA["vendors"].get(a.get("vendor", ""), {})
        cocc   = DATA["city_occupancy"].get(a.get("city", ""), {})
        avail  = availability_info(a)
        vneg   = vendor_negotiation_context(vendor)
        rows.append({
            "asset_id":            a["asset_id"],
            "location":            a["location"],
            "city":                a["city"],
            "size":                a["size"],
            "asset_type":          a.get("asset_type", ""),
            "sec_class":           a.get("sec_class", ""),
            "reach":               a.get("reach", 0),
            "grp":                 a.get("grp", 0),
            "vendor":              a.get("vendor", ""),
            "vendor_occ":          vendor.get("occupancy_pct", 0),
            "vendor_stance":       vneg["stance"],
            "city_occ":            cocc.get("pct", 0),
            "listed":              fmt(a.get("listed", 0)),
            "all_avg":             fmt(all_avg(a)),
            "bookings":            len(a.get("history", [])),
            "can_negotiate":       vendor.get("can_negotiate", True),
            "availability_status": avail["status"],
            "available_from":      avail["available_from"],
            "availability_msg":    avail["message"],
        })
    return jsonify({"assets": rows})


@app.route("/api/price", methods=["POST"])
def api_price():
    body   = request.json or {}
    brand  = body.get("brand", "")
    client = body.get("client", "")
    ids    = body.get("asset_ids", [])
    assets = [get_asset(DATA, i) for i in ids if get_asset(DATA, i)]
    rows   = []
    for a in assets:
        pr     = recommend_price(DATA, a, brand, client)
        vendor = DATA["vendors"].get(a.get("vendor", ""), {})
        cocc   = DATA["city_occupancy"].get(a.get("city", ""), {})
        avail  = availability_info(a)
        vneg   = vendor_negotiation_context(vendor)
        lb     = pr.get("last_booking")
        rows.append({
            "asset_id":            a["asset_id"],
            "location":            a["location"],
            "city":                a["city"],
            "vendor":              a.get("vendor", ""),
            "vendor_occupancy":    vneg["occupancy_pct"],
            "vendor_stance":       vneg["stance"],
            "city_occ_pct":        cocc.get("pct", 0),
            "city_occ_label":      occ_label(cocc.get("pct", 0)),
            "last_booking_client": lb.get("client", "") if lb else "",
            "last_booking_brand":  lb.get("brand", "") if lb else "",
            "last_booking_rate":   fmt(lb.get("rate")) if lb else "—",
            "last_booking_date":   lb.get("end", "") if lb else "",
            "all_avg":             fmt(all_avg(a)),
            "listed":              fmt(a.get("listed", 0)),
            "recommended":         pr["fmt_price"],
            "recommended_n":       pr["price"],
            "base_src":            pr["base_src"],
            "can_negotiate":       pr["can_negotiate"],
            "factors":             pr["factors"],
            "availability_status": avail["status"],
            "available_from":      avail["available_from"],
            "availability_msg":    avail["message"],
        })
    total = sum(r["recommended_n"] for r in rows)
    return jsonify({"brand": brand, "client": client, "results": rows,
                    "total": fmt(total), "total_n": total})


@app.route("/api/why-locations", methods=["POST"])
def api_why_locations():
    body   = request.json or {}
    brand  = body.get("brand", "")
    ids    = body.get("asset_ids", [])
    assets = [get_asset(DATA, i) for i in ids if get_asset(DATA, i)]
    ctx    = ctx_why_locations(DATA, assets)
    reply  = call_ai(
        "You are a senior Kinetic OOH planning expert in Pakistan. "
        "Explain asset selection using real data: reach, GRP, occupancy %, availability, "
        "asset type (Static/Digital), SEC class, booking history. Bullet points per asset. Under 300 words.",
        f"Why were these {len(assets)} assets recommended for {brand}?\n\n{json.dumps(ctx, indent=2)}"
    )
    return jsonify({"reasoning": reply})


@app.route("/api/why-price", methods=["POST"])
def api_why_price():
    body   = request.json or {}
    brand  = body.get("brand", "")
    client = body.get("client", "")
    ids    = body.get("asset_ids", [])
    assets = [get_asset(DATA, i) for i in ids if get_asset(DATA, i)]
    ctx    = ctx_why_price(DATA, assets, brand, client)
    reply  = call_ai(
        "You are a senior Kinetic OOH media buying expert in Pakistan. "
        "Explain pricing using: (1) client's last rate from bookings, "
        "(2) city occupancy % and demand, (3) vendor name + occupancy + negotiation stance. "
        "Format per asset: 'Owned by [Vendor] (X% occ). [Client] last paid PKR X on [date]. "
        "Recommended: PKR Y.' Bullet points per asset. Under 350 words.",
        f"Explain pricing for {client or brand} on these assets.\n\n{json.dumps(ctx, indent=2)}"
    )
    return jsonify({"reasoning": reply})


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    host = "0.0.0.0"   # required for Railway/cloud deployment
    print(f"🚀 Kinetic OOH Agent  →  http://localhost:{port}")
    app.run(host=host, port=port, debug=False)
