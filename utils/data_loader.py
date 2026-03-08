"""utils/data_loader.py — loads all Excel data including new asset fields and client-aware bookings"""
import os
import pandas as pd

BASE = os.path.join(os.path.dirname(__file__), "..", "data")

def _xl(name):
    return os.path.join(BASE, name)


def load_assets():
    df = pd.read_excel(_xl("assets.xlsx"), sheet_name="Assets")
    df.columns = [c.replace("\n", " ").strip() for c in df.columns]

    col_map = {
        "Asset ID":            "asset_id",
        "Location Name":       "location",
        "City":                "city",
        "Size (Auto)":         "size",
        "Past Bookings":       "past_bookings",
        "Vendor Name ★":       "vendor",
        "Monthly Reach ★":     "reach",
        "Weekly GRP ★":        "grp",
        "Listed Rate/14d ★":   "listed",
        "Availability Status": "availability_status",
        "Available From Date": "available_from",
        "Asset Type ★":        "asset_type",
        "Width (ft) ★":        "width_ft",
        "Height (ft) ★":       "height_ft",
        "SEC Class":           "sec_class",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    assets = {}
    for _, row in df.iterrows():
        aid = str(int(row["asset_id"])) if pd.notna(row.get("asset_id")) else None
        if not aid:
            continue

        avail_status = str(row.get("availability_status", "Available")).strip()
        avail_from   = row.get("available_from", "")
        if pd.isna(avail_from) or str(avail_from).strip() in ("", "nan", "—", "Now"):
            avail_from = ""
        else:
            avail_from = str(avail_from)[:10]

        asset_type = str(row.get("asset_type", "Static")).strip()
        if asset_type in ("nan", ""):
            asset_type = "Static"

        sec_class = str(row.get("sec_class", "")).strip()
        if sec_class in ("nan", ""):
            sec_class = ""

        assets[aid] = {
            "asset_id":            aid,
            "location":            str(row.get("location", "")),
            "city":                str(row.get("city", "")),
            "size":                str(row.get("size", "")),
            "vendor":              str(row.get("vendor", "")),
            "reach":               int(row.get("reach", 0) or 0),
            "grp":                 float(row.get("grp", 0) or 0),
            "listed":              int(row.get("listed", 0) or 0),
            "availability_status": avail_status,
            "available_from":      avail_from,
            "asset_type":          asset_type,
            "width_ft":            int(row.get("width_ft", 0) or 0),
            "height_ft":           int(row.get("height_ft", 0) or 0),
            "sec_class":           sec_class,
            "history":             [],
        }
    return assets


def load_bookings(assets):
    """Load bookings — supports Client column (Unilever, P&G, etc.) and Brand column."""
    df = pd.read_excel(_xl("bookings.xlsx"), sheet_name="Bookings")
    df.columns = [c.replace("\n", " ").strip() for c in df.columns]

    rate_col   = next((c for c in df.columns if "Final Rate" in c or "Rate" in c), None)
    client_col = next((c for c in df.columns if c.lower() == "client"), None)

    for _, row in df.iterrows():
        aid = str(int(row["Asset ID"])) if pd.notna(row.get("Asset ID")) else None
        if not aid or aid not in assets:
            continue

        rate = row.get(rate_col, 0)
        if pd.isna(rate):
            rate = 0

        client = ""
        if client_col:
            client = str(row.get(client_col, "")).strip()
            if client in ("nan", ""):
                client = ""

        entry = {
            "client":    client,
            "brand":     str(row.get("Brand", "")),
            "campaign":  str(row.get("Campaign", "")),
            "start":     str(row.get("Start Date", ""))[:10],
            "end":       str(row.get("End Date", ""))[:10],
            "site_days": int(row.get("Site Days", 0) or 0),
            "rate":      int(rate),
        }
        assets[aid]["history"].append(entry)
    return assets


def load_vendors():
    df = pd.read_excel(_xl("vendors.xlsx"), sheet_name="Vendors")
    df.columns = [c.replace("\n", " ").strip() for c in df.columns]
    vendors = {}
    for _, row in df.iterrows():
        name   = str(row.get("Vendor Name", "")).strip()
        total  = int(row.get("Total Assets in Network", 0) or 0)
        locked = int(row.get("Currently Locked/Booked", 0) or 0)
        pct    = round(locked / total * 100) if total else 0
        vendors[name] = {
            "total_assets":  total,
            "locked":        locked,
            "occupancy_pct": pct,
            "can_negotiate": pct < 70,
        }
    return vendors


def load_city_occupancy():
    df = pd.read_excel(_xl("city_occupancy.xlsx"), sheet_name="City_Occupancy")
    df.columns = [c.replace("\n", " ").strip() for c in df.columns]
    cities = {}
    for _, row in df.iterrows():
        city   = str(row.get("City", "")).strip()
        total  = int(row.get("Total Sites in City", 0) or 0)
        locked = int(row.get("Currently Locked ★", 0) or 0)
        pct    = round(locked / total * 100) if total else 0
        cities[city] = {"total": total, "locked": locked, "pct": pct}
    return cities


def load_brands():
    df = pd.read_excel(_xl("brand_sec_mapping.xlsx"), sheet_name="Brand_SEC_Mapping")
    brands = []
    for _, row in df.iterrows():
        b = str(row.get("brand_name", "")).strip()
        if b:
            brands.append(b)
    return brands


def get_all_clients(assets):
    """Return sorted list of unique client names from booking history."""
    clients = set()
    for a in assets.values():
        for h in a.get("history", []):
            c = h.get("client", "")
            if c:
                clients.add(c)
    return sorted(clients)


def load_all():
    assets   = load_assets()
    assets   = load_bookings(assets)
    vendors  = load_vendors()
    city_occ = load_city_occupancy()
    brands   = load_brands()
    clients  = get_all_clients(assets)
    cities   = sorted(set(a["city"] for a in assets.values() if a["city"]))
    return {
        "assets":         assets,
        "vendors":        vendors,
        "city_occupancy": city_occ,
        "cities":         cities,
        "brands":         brands,
        "clients":        clients,
    }
