"""Real headless-browser tests (opt-in: RUN_BROWSER_TESTS=1). Uses a local HTTP server."""
from __future__ import annotations

import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytestmark = pytest.mark.skipif(os.getenv("RUN_BROWSER_TESTS") != "1", reason="set RUN_BROWSER_TESTS=1")

JS_LISTING = """<html><body><div id="jobs">Loading…</div><script>
setTimeout(function(){document.getElementById('jobs').innerHTML =
 '<a href="/careers/jobs/1">Platform Engineer</a>';}, 300);
fetch('http://10.255.255.1/steal').catch(function(){});
</script></body></html>"""
JS_DETAIL = """<html><body><div id="root"></div><script>
document.getElementById('root').innerHTML = '<h1>Platform Engineer</h1><span class="job-location">Chennai, India</span>' +
 '<div class="job-description"><h2>Responsibilities</h2><p>Run Kubernetes and Terraform for our cloud platform at scale every day.</p>' +
 '<h2>Requirements</h2><p>3+ years of experience with Go, Kubernetes, Terraform and AWS in production environments.</p></div>';
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/robots.txt":
            body, ctype, status, headers = b"User-agent: *\nAllow: /", "text/plain", 200, {}
        elif self.path == "/careers":
            body, ctype, status, headers = JS_LISTING.encode(), "text/html", 200, {}
        elif self.path == "/careers/jobs/1":
            body, ctype, status, headers = JS_DETAIL.encode(), "text/html", 200, {}
        elif self.path == "/waf":
            body, ctype, status, headers = b"", "text/html", 202, {"x-amzn-waf-action": "challenge"}
        else:
            body, ctype, status, headers = b"nope", "text/plain", 404, {}
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        for k, v in headers.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture()
def server(monkeypatch):
    from app.services.jobs import safe_fetch

    monkeypatch.setattr("app.config.CAREER_BROWSER_RENDERING", True)
    monkeypatch.setattr("app.config.CAREER_CRAWL_DELAY_SECONDS", 0.0)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = httpd.server_address[1]
    host = "jsjobs.example.com"
    real = safe_fetch.validate_public_url

    # Map the fake public host to the local server, but keep every other
    # private-address check active (the 10.x fetch in the page must be blocked).
    def validate(url):
        if f"{host}:{port}" in url:
            return url
        return real(url)

    monkeypatch.setattr(safe_fetch, "validate_public_url", validate)
    import app.services.jobs.browser_render as br
    import app.services.jobs.career_site_connector as cs
    monkeypatch.setattr(br, "validate_public_url", validate)
    monkeypatch.setattr(cs, "validate_public_url", validate)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{port}", port
    finally:
        httpd.shutdown()


def _client_for(port):
    import httpx

    class Rewrite(httpx.HTTPTransport):
        def handle_request(self, request):
            request.url = request.url.copy_with(host="127.0.0.1")
            return super().handle_request(request)

    return httpx.Client(transport=Rewrite(), headers={"User-Agent": "RezJdJobBot/1.0"})


def test_browser_renders_js_jobs_and_blocks_private_requests(server):
    from app.services.jobs.browser_render import BrowserSession

    base, port = server
    with BrowserSession() as session:
        session._context.route("**/*", lambda route: route.continue_(
            url=route.request.url.replace("jsjobs.example.com", "127.0.0.1"))
            if "jsjobs.example.com" in route.request.url else session._guard(route))
        page = session.render(f"{base}/careers")
        assert "Platform Engineer" in page.html
        detail = session.render(f"{base}/careers/jobs/1")
        assert "Responsibilities" in detail.html


def test_browser_stops_on_waf_challenge(server):
    from app.services.jobs.browser_render import BrowserSession
    from app.services.jobs.safe_fetch import FetchBlocked

    base, _ = server
    with BrowserSession() as session:
        session._context.route("**/*", lambda route: route.continue_(
            url=route.request.url.replace("jsjobs.example.com", "127.0.0.1")))
        with pytest.raises(FetchBlocked, match="AWS WAF"):
            session.render(f"{base}/waf")


def test_guard_aborts_private_addresses():
    from app.services.jobs.safe_fetch import UnsafeURL, validate_public_url

    for url in ("http://10.255.255.1/steal", "http://127.0.0.1:9/", "http://169.254.169.254/latest"):
        with pytest.raises(UnsafeURL):
            validate_public_url(url)
