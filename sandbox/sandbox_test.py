"""Connects the agent to a TEST Zoho account, runs read-only checks, then opens it.

Keys are typed in here, kept in memory only, and never saved or shown.
"""
import csv
import os
import sys
import warnings
from getpass import GetPassWarning, getpass
from pathlib import Path

CODE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE))

import requests  # noqa: E402

from agent import cli  # noqa: E402
from agent.claude_client import ClaudeAPIError, ClaudeClient  # noqa: E402
from agent.tools import dispatch, use_crm  # noqa: E402
from crm.client import CRMError  # noqa: E402
from crm.zoho import ZohoCRMClient  # noqa: E402


# This kit supports US Zoho accounts only. Both addresses are fixed here so that
# nothing already set on the computer can send the keys somewhere else.
ACCOUNTS_URL = "https://accounts.zoho.com"
API_DOMAIN = "https://www.zohoapis.com"


def secret(label):
    value = ""
    while not value:
        with warnings.catch_warnings():
            # getpass only warns, then shows the text, if it cannot hide it.
            warnings.simplefilter("error", GetPassWarning)
            try:
                value = getpass(f"{label} (hidden, right-click to paste): ").strip()
            except GetPassWarning:
                sys.exit("This window cannot hide what you type. Run start-test.bat instead.")
    return value


def exchange(client_id, client_secret, code):
    """Swaps the short-lived code for a refresh token."""
    try:
        resp = requests.post(
            f"{ACCOUNTS_URL}/oauth/v2/token",
            data={
                "grant_type": "authorization_code",
                "client_id": client_id,
                "client_secret": client_secret,
                "code": code,
            },
            timeout=30,
            allow_redirects=False,
        )
        body = resp.json()
    except (requests.RequestException, ValueError) as exc:
        sys.exit(f"Could not reach Zoho ({type(exc).__name__}).")
    if not isinstance(body, dict) or not body.get("refresh_token"):
        reason = body.get("error", "no refresh token returned") if isinstance(body, dict) else "?"
        sys.exit(f"Zoho refused the sign-in: {reason}. Codes expire fast, so make a new one and retry.")
    if body.get("api_domain") != API_DOMAIN:
        sys.exit("This is not a US Zoho account, which is all this kit supports. Tell Claude.")
    return body["refresh_token"]


def imported_contacts(company):
    """(name, email, company) for each contact of `company` in the import file."""
    path = Path(__file__).resolve().parent / "test-data" / "2-contacts.csv"
    with open(path, encoding="utf-8", newline="") as f:
        return {
            (f"{r['First Name']} {r['Last Name']}", r["Email"].lower(), r["Account Name"])
            for r in csv.DictReader(f)
            if r["Account Name"] == company
        }


def check_claude():
    result = ClaudeClient().messages_create(
        [{"role": "user", "content": "Reply with exactly one word: READY"}], "Follow the request.", []
    )
    text = "".join(b["text"] for b in result["content"] if b["type"] == "text")
    ok = result.get("stop_reason") == "end_turn" and text.strip(" .!\n").upper() == "READY"
    return ok, f"replied {text[:40]!r} (stop reason: {result.get('stop_reason')})"


def check_deal():
    result = dispatch("get_deal_status", {"company": "Acme Corp"})
    fields = ("name", "company", "stage", "amount", "expected_close")
    got = [tuple(d[f] for f in fields) for d in result.get("deals", [])]
    expected = [("Website Redesign", "Acme Corp", "Qualification", 18400, "2027-03-15")]
    return got == expected and result["total"] == 1, f"returned: {got}"


def check_ambiguous():
    names = dispatch("get_deal_status", {"company": "Acme"}).get("matching_companies")
    return names == ["Acme Bakery", "Acme Corp"], f"matches: {names}"


def check_contact():
    found = dispatch("search_contacts", {"query": "Tom Reyes"})
    ok = found == {"total": 1, "contacts": [{"name": "Tom Reyes", "company": "Blue Harbor Logistics"}]}
    return ok, f"returned: {found}"


def check_pages(crm):
    contacts = crm.search_contacts("Bulk Test Co")
    expected = imported_contacts("Bulk Test Co")
    got = {(c.name, c.email.lower(), c.company) for c in contacts}
    unique = len({c.id for c in contacts})
    ok = len(contacts) == unique == len(expected) == 205 and got == expected
    return ok, (
        f"{len(contacts)} records, {unique} unique, "
        f"{len(expected - got)} missing, {len(got - expected)} unexpected"
    )


def check_duplicate(crm):
    hit = crm.find_duplicate("Someone Else", "MARIA.DELGADO@ACMECORP.EXAMPLE")
    got = (hit.name, hit.email.lower(), hit.company) if hit else None
    return got == ("Maria Delgado", "maria.delgado@acmecorp.example", "Acme Corp"), f"found: {got}"


def run_checks(crm):
    """Runs every read-only check and returns whether all of them passed."""
    all_passed = True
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
        except Exception as exc:  # a broken check must never look like a pass
            ok, detail = False, f"unexpected {type(exc).__name__}"
        all_passed = all_passed and ok
        print(f"[{'PASS' if ok else 'FAIL'}] {label}: {detail}")
    return all_passed


def main():
    print("Use a TEST Zoho account only.\n")
    os.environ["ANTHROPIC_API_KEY"] = secret("Anthropic API key")
    client_id = secret("Zoho Client ID")
    client_secret = secret("Zoho Client Secret")
    print("\nNow generate the code in Zoho and paste it here quickly.")
    refresh = exchange(client_id, client_secret, secret("Zoho code"))
    os.environ.update(
        ZOHO_CLIENT_ID=client_id,
        ZOHO_CLIENT_SECRET=client_secret,
        ZOHO_REFRESH_TOKEN=refresh,
        ZOHO_ACCOUNTS_URL=ACCOUNTS_URL,
    )
    crm = ZohoCRMClient.from_env()
    use_crm(crm)

    print("\nREAD-ONLY CHECKS")
    if not run_checks(crm):
        sys.exit(
            "\nStopped: a check failed, so the agent was not opened and nothing was "
            "written to Zoho.\nSend Claude the lines above."
        )

    print("\nAll checks passed. The agent opens for tests 6, 7 and 8. Follow START-HERE.txt.\n")
    sys.exit(cli.main())


if __name__ == "__main__":
    main()
