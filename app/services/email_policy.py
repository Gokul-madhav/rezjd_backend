"""Server-side disposable-email policy.

The browser check is a UX nicety only; this list is authoritative.  Keeping it
on the server means a modified client cannot bypass it.  Addresses with no
business email-like shape are treated as disposable.
"""
from __future__ import annotations

import re

_EMAIL_RE = re.compile(r"^[^@\s]+@([A-Za-z0-9-]+\.)+[A-Za-z]{2,}$")

DISPOSABLE_DOMAINS = frozenset(
    {
        "mailinator.com", "guerrillamail.com", "guerrillamail.net",
        "guerrillamail.org", "guerrillamail.biz", "guerrillamail.de",
        "guerrillamail.info", "guerrillamailblock.com", "sharklasers.com",
        "grr.la", "tempmail.com", "temp-mail.org", "temp-mail.io",
        "throwam.com", "spam4.me", "yopmail.com", "yopmail.fr",
        "cool.fr.nf", "jetable.fr.nf", "nospam.ze.tc", "nomail.xl.cx",
        "mega.zik.dj", "speed.1s.fr", "courriel.fr.nf", "moncourrier.fr.nf",
        "monemail.fr.nf", "monmail.fr.nf", "trashmail.com", "trashmail.at",
        "trashmail.io", "trashmail.me", "trashmail.net", "trashmail.org",
        "trashmail.xyz", "mailnull.com", "spamgourmet.com", "spamgourmet.net",
        "spamgourmet.org", "maildrop.cc", "discard.email", "discardmail.com",
        "discardmail.de", "spamspot.com", "spamthisplease.com",
        "mailnesia.com", "spamfree24.org", "spamfree24.de", "spamfree24.eu",
        "spamfree24.info", "spamfree24.net", "getairmail.com", "filzmail.com",
        "fakeinbox.com", "mailnew.com", "spam.la", "fastacura.com",
        "spamevader.com", "tempinbox.com", "mailsiphon.com", "mailscrap.com",
        "dispostable.com", "mailexpire.com", "spamgoblin.com",
        "spamgoblin.net", "spamherelots.com", "spamhereplease.com",
        "thisisnotmyrealemail.com", "mailzilla.com", "mailzilla.org",
        "10minutemail.com", "10minutemail.net", "10minutemail.org",
        "10minutemail.de", "20minutemail.com", "mohmal.com", "zetmail.com",
        "getnada.com", "tempsky.com", "crazymailing.com", "spamexciter.com",
        "emailondeck.com", "burnermail.io", "mintemail.com", "mailpoof.com",
        "guerrillamail.biz", "spambox.us", "spamdecoy.net", "spamex.com",
        "tempail.com", "tempinbox.co.uk", "tempr.email", "throwawaymail.com",
        "trbvm.com", "wegwerfmail.de", "wegwerfmail.net", "wegwerfmail.org",
        "wh4f.org", "willselfdestruct.com", "xagloo.com", "xemaps.com",
        "xents.com", "xmaily.com", "xoxy.net", "yep.it", "yuurok.com",
        "zehnminuten.de", "zehnminutenmail.de", "zippymail.info",
        "zoaxe.com", "zoemail.org",
    }
)


def normalize_email(email: str | None) -> str:
    return (email or "").strip().lower()


def is_disposable_email(email: str | None) -> bool:
    value = normalize_email(email)
    if not _EMAIL_RE.match(value):
        return True
    domain = value.rsplit("@", 1)[-1].strip(".")
    if domain in DISPOSABLE_DOMAINS:
        return True
    # Also block subdomains of known disposable providers.
    return any(domain.endswith("." + d) for d in DISPOSABLE_DOMAINS)
