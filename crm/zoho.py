"""Live Zoho CRM client (REST API v8).

Reads go through COQL (Zoho's query API) because it can join deals and
contacts to their account name and does not have the search API's indexing
delay. Zoho does not document how to escape quotes in COQL strings, so user
text is never sent verbatim: `_safe_fragment` picks a piece that cannot break
out of the string, and the full text is then matched locally.
"""
from __future__ import annotations

import os
import re
import time
from typing import Any, Iterator, Optional

import requests

from crm.client import (
    Contact,
    CRMClient,
    CRMError,
    CRMWriteUnknown,
    Deal,
    similar_names,
)

API_VERSION = "v8"
TIMEOUT = 30
PAGE_SIZE = 200  # the most COQL returns per call
MAX_PAGES = 10

DEFAULT_ACCOUNTS_URL = "https://accounts.zoho.com"

# Zoho's data centers: sign-in address -> API address. Keys and tokens are never
# sent anywhere else.
API_DOMAINS = {
    "https://accounts.zoho.com": "https://www.zohoapis.com",
    "https://accounts.zoho.eu": "https://www.zohoapis.eu",
    "https://accounts.zoho.in": "https://www.zohoapis.in",
    "https://accounts.zoho.com.au": "https://www.zohoapis.com.au",
    "https://accounts.zoho.jp": "https://www.zohoapis.jp",
    "https://accounts.zohocloud.ca": "https://www.zohoapis.ca",
    "https://accounts.zoho.com.cn": "https://www.zohoapis.com.cn",
}

REQUIRED_ENV = ("ZOHO_CLIENT_ID", "ZOHO_CLIENT_SECRET", "ZOHO_REFRESH_TOKEN")


def _safe_fragment(text: str) -> str:
    """The longest run of letters, digits, spaces and ``. - &`` in `text`."""
    runs = re.findall(r"[\w .&-]+", text)
    return max((r.strip() for r in runs), key=len, default="")


class ZohoCRMClient(CRMClient):
    def __init__(
        self,
        client_id: str,
        client_secret: str,
        refresh_token: str,
        accounts_url: str = DEFAULT_ACCOUNTS_URL,
    ):
        accounts_url = accounts_url.rstrip("/")
        if accounts_url not in API_DOMAINS:
            raise CRMError(f"ZOHO_ACCOUNTS_URL must be one of: {', '.join(API_DOMAINS)}")
        self._credentials = {
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        }
        self._accounts_url = accounts_url
        self._api_domain = API_DOMAINS[accounts_url]
        self._access_token = ""
        self._expires_at = 0.0
        # Emails of leads whose creation Zoho never confirmed or rejected.
        self._unconfirmed: set[str] = set()

    @classmethod
    def from_env(cls) -> "ZohoCRMClient":
        missing = [name for name in REQUIRED_ENV if not os.environ.get(name)]
        if missing:
            raise CRMError(f"Missing Zoho settings: {', '.join(missing)}")
        return cls(
            *(os.environ[name] for name in REQUIRED_ENV),
            accounts_url=os.environ.get("ZOHO_ACCOUNTS_URL") or DEFAULT_ACCOUNTS_URL,
        )

    # --- transport ---

    def _refresh(self) -> None:
        # Credentials go in the body, not the URL, so they stay out of logs.
        resp = self._send(
            "POST", f"{self._accounts_url}/oauth/v2/token", data=self._credentials
        )
        body = self._json(resp)
        if not body.get("access_token") or not body.get("api_domain"):
            reason = body.get("error", f"HTTP {resp.status_code}")
            raise CRMError(f"Zoho sign-in failed: {reason}")
        if body["api_domain"] != self._api_domain:
            raise CRMError(
                "Zoho sign-in returned an unexpected API address, so the token was not used"
            )
        self._access_token = body["access_token"]
        # Refresh a minute early so a token never expires mid-request.
        self._expires_at = time.monotonic() + int(body.get("expires_in", 3600)) - 60

    def _request(
        self, path: str, payload: dict[str, Any], write: bool = False
    ) -> Optional[dict[str, Any]]:
        """The response body, or None for HTTP 204 (no content)."""
        for attempt in range(2):
            if time.monotonic() >= self._expires_at:
                self._refresh()
            try:
                resp = self._send(
                    "POST",
                    f"{self._api_domain}/crm/{API_VERSION}/{path}",
                    json=payload,
                    headers={"Authorization": f"Zoho-oauthtoken {self._access_token}"},
                )
                if resp.status_code == 204:
                    return None
                body = self._json(resp)
                if resp.status_code >= 500:
                    raise CRMError(f"Zoho error {resp.status_code}")
            except CRMError as exc:
                if write:
                    raise _write_unknown(str(exc)) from exc
                raise
            code = body.get("code")
            if resp.status_code == 401 and code == "INVALID_TOKEN" and attempt == 0:
                self._expires_at = 0.0  # revoked early: refresh and retry once
                continue
            if write and not resp.ok and "data" not in body and not _is_error_code(code):
                raise _write_unknown(f"Zoho error {resp.status_code}")
            if not resp.ok and "data" not in body:
                raise CRMError(
                    f"Zoho error {resp.status_code}: "
                    f"{body.get('code', 'unknown')} {body.get('message', '')}".strip()
                )
            return body
        raise AssertionError("unreachable")

    @staticmethod
    def _send(method: str, url: str, **kwargs: Any) -> requests.Response:
        try:
            # Every request carries a credential, so never follow a redirect.
            resp = requests.request(
                method, url, timeout=TIMEOUT, allow_redirects=False, **kwargs
            )
        except requests.RequestException as exc:
            raise CRMError(f"Could not reach Zoho ({type(exc).__name__})") from exc
        if 300 <= resp.status_code < 400:
            raise CRMError("Zoho sent an unexpected redirect, which was not followed")
        return resp

    @staticmethod
    def _json(resp: requests.Response) -> dict[str, Any]:
        try:
            body = resp.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            raise CRMError(f"Unexpected response from Zoho (HTTP {resp.status_code})")
        return body

    def _query(self, select_query: str) -> list[dict[str, Any]]:
        """All matching rows. Raises rather than return a partial result.

        `select_query` needs an `order by` ending in `id`, so that the order
        is the same for every page.
        """
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for page in range(MAX_PAGES):
            body = self._request(
                "coql",
                {"select_query": f"{select_query} limit {page * PAGE_SIZE}, {PAGE_SIZE}"},
            )
            if body is None and not rows:  # nothing matches
                return rows
            if body is None:  # but the previous page said there was more
                raise CRMError("Zoho records changed while they were being read. Try again.")
            data, info = body.get("data"), body.get("info")
            more = info.get("more_records") if isinstance(info, dict) else None
            if (
                not isinstance(data, list)
                or not all(isinstance(r, dict) and r.get("id") for r in data)
                or not isinstance(more, bool)
            ):
                raise CRMError("Zoho returned an incomplete response, so results may be missing")
            ids = [str(r["id"]) for r in data]
            if len(set(ids)) < len(ids) or not seen.isdisjoint(ids):
                raise CRMError("Zoho records changed while they were being read. Try again.")
            seen.update(ids)
            rows += data
            if not more:
                return rows
        raise CRMError(f"More than {len(rows)} Zoho records match. Use a more specific search.")

    # --- CRMClient ---

    def search_contacts(self, query: str) -> list[Contact]:
        company = _safe_fragment(query)
        if not company:
            return []
        # First and last names are separate fields, so look up one word of a
        # full name and check the rest locally.
        word = max(company.split(), key=len)
        rows = self._query(
            "select First_Name, Last_Name, Email, Phone, Account_Name.Account_Name "
            f"from Contacts where ((First_Name like '%{word}%' or Last_Name like '%{word}%') "
            f"or Account_Name.Account_Name like '%{company}%') order by id"
        )
        q = query.lower()
        contacts = [_person(r, "Account_Name.Account_Name") for r in rows]
        return [c for c in contacts if q in c.name.lower() or q in c.company.lower()]

    def find_deals(self, company: str) -> list[Deal]:
        fragment = _safe_fragment(company)
        if not fragment:
            return []
        rows = self._query(
            "select Deal_Name, Stage, Amount, Closing_Date, Account_Name.Account_Name "
            f"from Deals where Account_Name.Account_Name like '%{fragment}%' "
            "order by Modified_Time desc, id desc"
        )
        return [
            Deal(
                id=r["id"],
                name=r.get("Deal_Name") or "",
                company=r.get("Account_Name.Account_Name") or "",
                stage=r.get("Stage") or "",
                amount=r.get("Amount"),
                expected_close=r.get("Closing_Date"),
            )
            for r in rows
            if company.lower() in (r.get("Account_Name.Account_Name") or "").lower()
        ]

    def find_duplicate(self, name: str, email: str) -> Optional[Contact]:
        local, _, domain = email.rpartition("@")
        domain = domain.lower()
        if not re.fullmatch(r"[a-z0-9.-]+", domain):
            raise CRMError(f"Unsupported email domain: {domain}")

        if re.fullmatch(r"[A-Za-z0-9._+-]+", local):
            same_email = f"Email in ('{email}', '{email.lower()}')"
        else:  # e.g. an apostrophe, which cannot go in a query
            same_email = f"Email like '%@{domain}'"
        for person in self._people(same_email):
            if person.email.lower() == email.lower():
                return person

        # Shared domains such as gmail.com have many people, so narrow by the
        # first letter of the last name.
        initial = _safe_fragment(name.split()[-1])[:1]
        for person in self._people(f"(Email like '%@{domain}' and Last_Name like '{initial}%')"):
            if similar_names(person.name, name):
                return person
        return None

    def _people(self, where: str) -> Iterator[Contact]:
        """Matching contacts, then matching leads."""
        for module, company_field in (
            ("Contacts", "Account_Name.Account_Name"),
            ("Leads", "Company"),
        ):
            for row in self._query(
                f"select First_Name, Last_Name, Email, Phone, {company_field} "
                f"from {module} where {where} order by id"
            ):
                yield _person(row, company_field)

    def create_lead(self, name: str, company: str, email: str) -> str:
        key = email.lower()
        if key in self._unconfirmed:
            raise CRMError(
                f"Not attempted: an earlier lead for {email} was never confirmed. Check Zoho; "
                "if the lead is not there, restart the assistant to try again."
            )
        first, _, last = name.rpartition(" ")
        record = {"Last_Name": last, "Company": company, "Email": email}
        if first:
            record["First_Name"] = first

        # Unconfirmed until Zoho clearly accepts or rejects it, so that an
        # interruption at any point still blocks a repeat.
        self._unconfirmed.add(key)
        try:
            lead_id = self._insert_lead(record)
        except CRMWriteUnknown:
            raise
        except CRMError:
            self._unconfirmed.discard(key)
            raise
        self._unconfirmed.discard(key)
        return lead_id

    def _insert_lead(self, record: dict[str, str]) -> str:
        body = self._request(
            "Leads",
            {
                "data": [record],
                # Zoho runs automations and cadences on new records by default,
                # which could email the lead. The user only approved the record.
                "trigger": [],
                "skip_feature_execution": [{"name": "cadences"}],
            },
            write=True,
        )
        data = body.get("data") if body else None
        result = data[0] if isinstance(data, list) and len(data) == 1 else None
        if isinstance(result, dict):
            details = result.get("details")
            lead_id = details.get("id") if isinstance(details, dict) else None
            if result.get("code") == "SUCCESS" and lead_id:
                return str(lead_id)
            if result.get("status") == "error" and _is_error_code(result.get("code")):
                raise CRMError(
                    f"Zoho did not create the lead: {result['code']} "
                    f"{result.get('message', '')}".strip()
                )
        raise _write_unknown("Zoho sent an unclear response")


def _is_error_code(code: Any) -> bool:
    """Whether `code` looks like a Zoho error code, e.g. INVALID_DATA."""
    return isinstance(code, str) and code != "SUCCESS" and bool(re.fullmatch(r"[A-Z][A-Z_]+", code))


def _write_unknown(reason: str) -> CRMWriteUnknown:
    return CRMWriteUnknown(
        f"{reason}. The record may have been created: check Zoho before retrying."
    )


def _person(row: dict[str, Any], company_field: str) -> Contact:
    return Contact(
        id=row["id"],
        name=" ".join(filter(None, (row.get("First_Name"), row.get("Last_Name")))),
        company=row.get(company_field) or "",
        email=row.get("Email") or "",
        phone=row.get("Phone") or "",
    )
