"""Connects the agent to a TEST Zoho account, runs read-only checks, then opens it.

Keys are typed in here, kept in memory only, and never saved or shown.
"""
import os
import sys
from getpass import getpass
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE))

import requests  # noqa: E402

from agent import cli  # noqa: E402
from agent.claude_client import ClaudeAPIError, ClaudeClient  # noqa: E402
from agent.tools import dispatch, use_crm  # noqa: E402
from crm.client import CRMError  # noqa: E402
from crm.zoho import ZohoCRMClient  # noqa: E402


def secret(label):
    value = ""
    while not value:
        value = getpass(f"{label} (hidden, right-click to paste): ").strip()
    return value


def exchange(client_id, client_secret, code):
    """Swaps the short-lived code for a refresh token."""
    try:
        resp = requests.post(
            "https://accounts.zoho.com/oauth/v2/token",
            data={
                "grant_type": "authorization_code",
                "client_id": client_id,
                "client_secret": client_secret,
                "code": code,
            },
            timeout=30,
        )
        body = resp.json()
    except (requests.RequestException, ValueError) as exc:
        sys.exit(f"Could not reach Zoho ({type(exc).__name__}).")
    if not isinstance(body, dict) or not body.get("refresh_token"):
        reason = body.get("error", "no refresh token returned") if isinstance(body, dict) else "?"
        sys.exit(f"Zoho refused the sign-in: {reason}. Codes expire fast, so make a new one and retry.")
    return body["refresh_token"]


def check_claude():
    ClaudeClient().messages_create([{"role": "user", "content": "Say OK."}], "Reply briefly.", [])
    return True, "Claude replied"


def check_deal():
    deal = dispatch("get_deal_status", {"company": "Acme Corp"}).get("deals", [{}])[0]
    got = (deal.get("stage"), deal.get("amount"), deal.get("expected_close"))
    return got == ("Qualification", 18400, "2027-03-15"), f"stage, amount, close date: {got}"


def check_ambiguous():
    names = dispatch("get_deal_status", {"company": "Acme"}).get("matching_companies")
    return names == ["Acme Bakery", "Acme Corp"], f"matches: {names}"


def check_contact():
    found = dispatch("search_contacts", {"query": "Tom Reyes"})
    ok = found["contacts"] == [{"name": "Tom Reyes", "company": "Blue Harbor Logistics"}]
    return ok, f"returned: {found['contacts']}"


def check_pages(crm):
    ids = [c.id for c in crm.search_contacts("Bulk Test Co")]
    return len(ids) == len(set(ids)) == 205, f"{len(ids)} records, {len(set(ids))} unique"


def check_duplicate(crm):
    hit = crm.find_duplicate("Someone Else", "MARIA.DELGADO@ACMECORP.EXAMPLE")
    return hit is not None and hit.name == "Maria Delgado", f"found: {hit.name if hit else None}"


def main():
    print("Use a TEST Zoho account only.\n")
    os.environ["ANTHROPIC_API_KEY"] = secret("Anthropic API key")
    client_id = secret("Zoho Client ID")
    client_secret = secret("Zoho Client Secret")
    print("\nNow generate the code in Zoho and paste it here quickly.")
    refresh = exchange(client_id, client_secret, secret("Zoho code"))
    os.environ.update(
        ZOHO_CLIENT_ID=client_id, ZOHO_CLIENT_SECRET=client_secret, ZOHO_REFRESH_TOKEN=refresh
    )
    crm = ZohoCRMClient.from_env()
    use_crm(crm)

    print("\nREAD-ONLY CHECKS")
    for label, check in [
        ("1a Claude sign-in", check_claude),
        ("1b Zoho sign-in + deal lookup (2)", check_deal),
        ("2b 'Acme' asks which company", check_ambiguous),
        ("3  Contact lookup", check_contact),
        ("4  205 contacts across pages", lambda: check_pages(crm)),
        ("5  Mixed-case duplicate email", lambda: check_duplicate(crm)),
    ]:
        try:
            ok, detail = check()
        except (ClaudeAPIError, CRMError) as exc:
            ok, detail = False, str(exc)
        print(f"[{'PASS' if ok else 'FAIL'}] {label}: {detail}")

    print("\nNow the agent opens for tests 6, 7 and 8. Follow START-HERE.txt.\n")
    sys.exit(cli.main())


if __name__ == "__main__":
    main()
