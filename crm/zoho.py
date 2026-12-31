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
        accounts_url: str = "https://accounts.zoho.com",
    ):
        self._credentials = {
            "client_id": client_id,
            "client_secret": client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        }
        self._accounts_url = accounts_url.rstrip("/")
        self._access_token = ""
        self._api_domain = ""
        self._expires_at = 0.0

    @classmethod
    def from_env(cls) -> "ZohoCRMClient":
        missing = [name for name in REQUIRED_ENV if not os.environ.get(name)]
        if missing:
            raise CRMError(f"Missing Zoho settings: {', '.join(missing)}")
        return cls(
            *(os.environ[name] for name in REQUIRED_ENV),
            accounts_url=os.environ.get("ZOHO_ACCOUNTS_URL") or "https://accounts.zoho.com",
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
        self._access_token = body["access_token"]
        self._api_domain = body["api_domain"].rstrip("/")
        # Refresh a minute early so a token never expires mid-request.
        self._expires_at = time.monotonic() + int(body.get("expires_in", 3600)) - 60

    def _request(
        self, path: str, payload: dict[str, Any], write: bool = False
    ) -> dict[str, Any]:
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
                    return {}
                body = self._json(resp)
                if resp.status_code >= 500:
                    raise CRMError(f"Zoho error {resp.status_code}")
            except CRMError as exc:
                if write:
                    raise CRMWriteUnknown(
                        f"{exc}. The record may have been created: check Zoho before retrying."
                    ) from exc
                raise
            if body.get("code") == "INVALID_TOKEN" and attempt == 0:
                self._expires_at = 0.0  # revoked early: refresh and retry once
                continue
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
            return requests.request(method, url, timeout=TIMEOUT, **kwargs)
        except requests.RequestException as exc:
            raise CRMError(f"Could not reach Zoho ({type(exc).__name__})") from exc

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

        `select_query` needs an `order by` so that pages do not overlap.
        """
        rows: list[dict[str, Any]] = []
        for page in range(MAX_PAGES):
            body = self._request(
                "coql",
                {"select_query": f"{select_query} limit {PAGE_SIZE} offset {page * PAGE_SIZE}"},
            )
            rows += body.get("data") or []
            if not (body.get("info") or {}).get("more_records"):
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
            "order by Modified_Time desc"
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
        first, _, last = name.rpartition(" ")
        record = {"Last_Name": last, "Company": company, "Email": email}
        if first:
            record["First_Name"] = first
        body = self._request(
            "Leads",
            {
                "data": [record],
                # Zoho runs workflows and cadences on new records by default,
                # which could email the lead. The user only approved the record.
                "trigger": [],
                "skip_feature_execution": [{"name": "cadences"}],
            },
            write=True,
        )
        result = (body.get("data") or [{}])[0]
        if result.get("code") != "SUCCESS":
            raise CRMError(
                f"Zoho did not create the lead: {result.get('code', 'unknown')} "
                f"{result.get('message', '')}".strip()
            )
        return result["details"]["id"]


def _person(row: dict[str, Any], company_field: str) -> Contact:
    return Contact(
        id=row["id"],
        name=" ".join(filter(None, (row.get("First_Name"), row.get("Last_Name")))),
        company=row.get(company_field) or "",
        email=row.get("Email") or "",
        phone=row.get("Phone") or "",
    )
