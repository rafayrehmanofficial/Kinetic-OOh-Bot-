"""utils/planner.py — planning helpers with brand/client-aware pricing"""


def fmt(v):
    if v is None:
        return "—"
    try:
        v = float(v)
        if v == 0:
            return "—"
        return f"PKR {v:,.0f}"
    except Exception:
        return "—"


def occ_label(pct):
    if pct is None:
        return "Unknown"
    if pct >= 85:
        return "Very High"
    if pct >= 70:
        return "High"
    if pct >= 50:
        return "Medium"
    return "Low"


def all_avg(asset):
    hist = [h["rate"] for h in asset.get("history", []) if h.get("rate", 0) > 0]
    return round(sum(hist) / len(hist)) if hist else 0


def client_avg(asset, client_kw):
    """Average rate for bookings matching a client name (e.g. 'Unilever')."""
    hist = [
        h["rate"]
        for h in asset.get("history", [])
        if client_kw.lower() in h.get("client", "").lower() and h.get("rate", 0) > 0
    ]
    return round(sum(hist) / len(hist)) if hist else None


def brand_avg(asset, brand_kw):
    """Average rate for bookings matching a brand name keyword."""
    hist = [
        h["rate"]
        for h in asset.get("history", [])
        if brand_kw.lower() in h.get("brand", "").lower() and h.get("rate", 0) > 0
    ]
    return round(sum(hist) / len(hist)) if hist else None


def last_entry_for_client(asset, client_kw):
    """Most recent booking entry for a given client."""
    hist = [
        h for h in asset.get("history", [])
        if client_kw.lower() in h.get("client", "").lower()
    ]
    if not hist:
        return None
    return sorted(hist, key=lambda h: h.get("end", ""), reverse=True)[0]


def last_entry_for_brand(asset, brand_kw):
    """Most recent booking entry for a given brand keyword."""
    hist = [
        h for h in asset.get("history", [])
        if brand_kw.lower() in h.get("brand", "").lower()
    ]
    if not hist:
        return None
    return sorted(hist, key=lambda h: h.get("end", ""), reverse=True)[0]


def last_entry(asset, brand_kw=None):
    """Most recent booking entry overall, or filtered by brand keyword."""
    hist = asset.get("history", [])
    if brand_kw:
        filtered = [h for h in hist if brand_kw.lower() in h.get("brand", "").lower()]
        hist = filtered if filtered else hist
    if not hist:
        return None
    return sorted(hist, key=lambda h: h.get("end", ""), reverse=True)[0]


def client_history_summary(asset, client_kw):
    """Return a structured summary of all bookings for a client."""
    hist = [
        h for h in asset.get("history", [])
        if client_kw.lower() in h.get("client", "").lower()
    ]
    if not hist:
        return None
    hist_sorted = sorted(hist, key=lambda h: h.get("end", ""), reverse=True)
    rates = [h["rate"] for h in hist_sorted if h.get("rate", 0) > 0]
    return {
        "total_bookings": len(hist_sorted),
        "last_booking":   hist_sorted[0],
        "avg_rate":       round(sum(rates) / len(rates)) if rates else 0,
        "min_rate":       min(rates) if rates else 0,
        "max_rate":       max(rates) if rates else 0,
        "all_bookings":   hist_sorted[:5],   # last 5
    }


def asset_spec_string(asset):
    """Human-readable spec string for an asset."""
    parts = []
    if asset.get("asset_type"):
        parts.append(asset["asset_type"])
    if asset.get("width_ft") and asset.get("height_ft"):
        parts.append(f"{asset['width_ft']}ft × {asset['height_ft']}ft")
    if asset.get("sec_class"):
        parts.append(f"SEC {asset['sec_class']}")
    return " | ".join(parts) if parts else ""


def filter_assets(DATA, city=None, sizes=None, asset_type=None,
                  sec_class=None, limit=None, available_only=False):
    results = []
    for a in DATA["assets"].values():
        if city and a["city"].lower() != city.lower():
            continue
        if sizes and a["size"] not in sizes:
            continue
        if asset_type and a.get("asset_type", "").lower() != asset_type.lower():
            continue
        if sec_class and a.get("sec_class", "") != sec_class:
            continue
        if available_only and a.get("availability_status", "").lower() != "available":
            continue
        results.append(a)
    results.sort(key=lambda x: x.get("reach", 0), reverse=True)
    return results[:limit] if limit else results


def get_asset(DATA, asset_id):
    return DATA["assets"].get(str(asset_id))


def recommend_price(DATA, asset, brand="", client=""):
    """
    Brand/client-aware pricing:
    Priority: client+brand history → client avg → brand avg → market avg → listed rate
    """
    vendor = DATA["vendors"].get(asset.get("vendor", ""), {})
    city   = asset.get("city", "")
    cocc   = DATA["city_occupancy"].get(city, {})

    listed = asset.get("listed", 0)
    aa     = all_avg(asset)

    # Determine base price with clear priority
    base      = None
    base_src  = ""
    last_book = None

    # 1. Client + brand specific history (most precise)
    if client and brand:
        hist = [
            h for h in asset.get("history", [])
            if client.lower() in h.get("client", "").lower()
            and brand.lower() in h.get("brand", "").lower()
            and h.get("rate", 0) > 0
        ]
        if hist:
            hist_sorted = sorted(hist, key=lambda x: x.get("end", ""), reverse=True)
            last_book   = hist_sorted[0]
            rates       = [h["rate"] for h in hist_sorted]
            base        = round(sum(rates) / len(rates))
            base_src    = f"Historical average for {client} / {brand} ({len(rates)} bookings)"

    # 2. Client-level history
    if base is None and client:
        ca = client_avg(asset, client)
        if ca:
            last_book = last_entry_for_client(asset, client)
            base      = ca
            base_src  = f"Client average ({client} — all brands on this asset)"

    # 3. Brand-level history (any client)
    if base is None and brand:
        kw = brand.split()[0]
        ba = brand_avg(asset, kw)
        if ba:
            last_book = last_entry_for_brand(asset, kw)
            base      = ba
            base_src  = f"Brand average ({brand}) across all clients"

    # 4. Market average (all bookings)
    if base is None and aa:
        last_book = last_entry(asset)
        base      = aa
        base_src  = "Market average (all bookings on this asset)"

    # 5. Listed rate fallback
    if base is None or base == 0:
        base     = listed
        base_src = "Listed rate (no booking history found)"

    # ── Demand multipliers ────────────────────────────────────────
    factors     = []
    multiplier  = 1.0

    city_pct = cocc.get("pct", 0)
    if city_pct >= 85:
        multiplier += 0.10
        factors.append(f"City occupancy {city_pct}% (Very High) → +10%")
    elif city_pct >= 70:
        multiplier += 0.05
        factors.append(f"City occupancy {city_pct}% (High) → +5%")
    else:
        factors.append(f"City occupancy {city_pct}% ({occ_label(city_pct)})")

    vendor_pct    = vendor.get("occupancy_pct", 0)
    can_negotiate = vendor.get("can_negotiate", True)
    if vendor_pct >= 85:
        multiplier += 0.08
        factors.append(f"Vendor occupancy {vendor_pct}% (Very High) → +8%")
    elif vendor_pct >= 70:
        multiplier += 0.04
        factors.append(f"Vendor occupancy {vendor_pct}% (High) → +4%")
    else:
        factors.append(f"Vendor occupancy {vendor_pct}% ({occ_label(vendor_pct)})")

    if not can_negotiate:
        factors.append("⚠️ Vendor unlikely to negotiate (high demand)")
    else:
        factors.append("✅ Vendor open to negotiation")

    price = round(base * multiplier / 25000) * 25000
    price = max(price, listed)

    return {
        "price":          price,
        "fmt_price":      fmt(price),
        "base":           base,
        "base_src":       base_src,
        "last_booking":   last_book,
        "can_negotiate":  can_negotiate,
        "factors":        factors,
        "vendor_pct":     vendor_pct,
        "city_pct":       city_pct,
    }


def check_availability(asset):
    status     = asset.get("availability_status", "Available").strip()
    avail_from = asset.get("available_from", "")
    is_available = status.lower() == "available"
    return {
        "status":        status,
        "is_available":  is_available,
        "available_from": avail_from,
        "message": (
            "✅ Available now"
            if is_available
            else f"🔴 Not Available — will be free from {avail_from}"
        ),
    }


def ctx_why_locations(DATA, assets):
    out = []
    for a in assets:
        vendor = DATA["vendors"].get(a.get("vendor", ""), {})
        cocc   = DATA["city_occupancy"].get(a.get("city", ""), {})
        avail  = check_availability(a)
        out.append({
            "asset_id":         a["asset_id"],
            "location":         a["location"],
            "city":             a["city"],
            "size":             a["size"],
            "asset_type":       a.get("asset_type", ""),
            "dimensions":       f"{a.get('width_ft',0)}ft × {a.get('height_ft',0)}ft",
            "sec_class":        a.get("sec_class", ""),
            "reach":            a.get("reach", 0),
            "grp":              a.get("grp", 0),
            "city_occ_pct":     cocc.get("pct", 0),
            "city_occ_label":   occ_label(cocc.get("pct", 0)),
            "vendor":           a.get("vendor", ""),
            "vendor_occ_pct":   vendor.get("occupancy_pct", 0),
            "availability":     avail["message"],
            "booking_count":    len(a.get("history", [])),
        })
    return out


def ctx_why_price(DATA, assets, brand, client=""):
    out = []
    for a in assets:
        vendor = DATA["vendors"].get(a.get("vendor", ""), {})
        cocc   = DATA["city_occupancy"].get(a.get("city", ""), {})
        pr     = recommend_price(DATA, a, brand, client)
        avail  = check_availability(a)

        client_hist = client_history_summary(a, client) if client else None

        hist_summary = [
            {"client": h.get("client",""), "brand": h["brand"],
             "rate": h["rate"], "end": h["end"]}
            for h in sorted(a.get("history", []), key=lambda x: x.get("end", ""), reverse=True)[:5]
        ]
        out.append({
            "asset_id":             a["asset_id"],
            "location":             a["location"],
            "city":                 a["city"],
            "asset_type":           a.get("asset_type", ""),
            "dimensions":           f"{a.get('width_ft',0)}ft × {a.get('height_ft',0)}ft",
            "sec_class":            a.get("sec_class", ""),
            "vendor":               a.get("vendor", ""),
            "vendor_occupancy_pct": vendor.get("occupancy_pct", 0),
            "can_negotiate":        vendor.get("can_negotiate", True),
            "city_occupancy_pct":   cocc.get("pct", 0),
            "listed_rate":          a.get("listed", 0),
            "all_bookings_avg":     all_avg(a),
            "client_avg":           client_avg(a, client) if client else None,
            "client_history":       client_hist,
            "recommended_price":    pr["price"],
            "base_src":             pr["base_src"],
            "last_booking":         pr.get("last_booking"),
            "adjustment_factors":   pr["factors"],
            "availability":         avail["message"],
            "recent_bookings":      hist_summary,
        })
    return out
