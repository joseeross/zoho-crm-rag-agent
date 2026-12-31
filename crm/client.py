"""CRM client interface + a mock implementation.

`ZohoCRMClient` documents the shape a live integration would take: Zoho's
REST API (https://www.zohoapis.com/crm/v7/) authenticated with an
OAuth 2.0 access token that's refreshed from a stored refresh token. It is
not wired up to a real org here (this is a self-directed demo, not a client
deliverable): its methods are stubs that raise NotImplementedError. Once they
are implemented, swapping `MockCRMClient` for `ZohoCRMClient` in
`agent/tools.py` is a one-line change.
"""
from __future__ import annotations

import difflib
import json
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class Contact:
    id: str
    name: str
    company: str
    email: str
    phone: str


@dataclass
class Deal:
    id: str
    name: str
    company: str
    stage: str
    amount: float
    expected_close: str


class CRMClient(ABC):
    """Interface both the mock and the real Zoho client implement."""

    @abstractmethod
    def search_contacts(self, query: str) -> list[Contact]:
        ...

    @abstractmethod
    def get_deal_status(self, company: str) -> Optional[Deal]:
        ...

    @abstractmethod
    def find_duplicate(self, name: str, email: str) -> Optional[Contact]:
        """An existing contact with the same email domain and a similar name."""
        ...

    @abstractmethod
    def create_lead(self, name: str, company: str, email: str) -> str:
        """Returns the new lead's ID."""
        ...


class ZohoCRMClient(CRMClient):
    """Stub for a Zoho CRM v7 REST client (not implemented in this demo).

    A working implementation needs:
      - ZOHO_CLIENT_ID / ZOHO_CLIENT_SECRET / ZOHO_REFRESH_TOKEN env vars
      - a token-refresh call to https://accounts.zoho.com/oauth/v2/token
        before each session (access tokens expire in 1h)
      - requests against https://www.zohoapis.com/crm/v7/{Contacts,Deals}
        with the `criteria` query param for search, and standard
        pagination via `page` / `per_page`

    Every method raises NotImplementedError — see MockCRMClient for the
    runnable demo path.
    """

    def __init__(self) -> None:
        self.client_id = os.environ.get("ZOHO_CLIENT_ID")
        self.client_secret = os.environ.get("ZOHO_CLIENT_SECRET")
        self.refresh_token = os.environ.get("ZOHO_REFRESH_TOKEN")

    def search_contacts(self, query: str) -> list[Contact]:
        raise NotImplementedError(
            "ZohoCRMClient is a stub. Use MockCRMClient for the demo."
        )

    def get_deal_status(self, company: str) -> Optional[Deal]:
        raise NotImplementedError(
            "ZohoCRMClient is a stub. Use MockCRMClient for the demo."
        )

    def find_duplicate(self, name: str, email: str) -> Optional[Contact]:
        raise NotImplementedError(
            "ZohoCRMClient is a stub. Use MockCRMClient for the demo."
        )

    def create_lead(self, name: str, company: str, email: str) -> str:
        raise NotImplementedError(
            "ZohoCRMClient is a stub. Use MockCRMClient for the demo."
        )


class MockCRMClient(CRMClient):
    """In-memory CRM backed by data/seed_crm.json — no network, no creds."""

    def __init__(self, seed_path: str | None = None):
        seed_path = seed_path or os.path.join(
            os.path.dirname(__file__), "..", "data", "seed_crm.json"
        )
        with open(seed_path, encoding="utf-8") as f:
            seed = json.load(f)
        self._contacts = [Contact(**c) for c in seed["contacts"]]
        self._deals = [Deal(**d) for d in seed["deals"]]
        self._next_id = 1000 + len(self._contacts)

    def search_contacts(self, query: str) -> list[Contact]:
        q = query.lower()
        return [
            c
            for c in self._contacts
            if q in c.name.lower() or q in c.company.lower()
        ]

    def get_deal_status(self, company: str) -> Optional[Deal]:
        q = company.lower()
        for d in self._deals:
            if q in d.company.lower():
                return d
        return None

    def find_duplicate(self, name: str, email: str) -> Optional[Contact]:
        domain = email.rpartition("@")[2].lower()
        for c in self._contacts:
            same_domain = c.email.rpartition("@")[2].lower() == domain
            similarity = difflib.SequenceMatcher(None, c.name.lower(), name.lower()).ratio()
            if same_domain and similarity >= 0.85:
                return c
        return None

    def create_lead(self, name: str, company: str, email: str) -> str:
        self._next_id += 1
        lead_id = f"LEAD-{self._next_id}"
        self._contacts.append(
            Contact(id=lead_id, name=name, company=company, email=email, phone="")
        )
        return lead_id
