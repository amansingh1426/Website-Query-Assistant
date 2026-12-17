"""Single-hop HTTPS ingestion with a validated, pinned destination."""
import http.client
import ipaddress
import socket
from urllib.parse import urlsplit

LIMIT = 2_000_000


def destination(url):
    parts = urlsplit(url)
    host = parts.hostname
    if (parts.scheme != "https" or not host or parts.username is not None
            or parts.port not in (None, 443) or "%" in host or "\\" in host):
        raise ValueError("Expected public HTTPS without credentials")
    addresses = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    for entry in addresses:
        ip = ipaddress.ip_address(entry[4][0])
        if not ip.is_global or ip.is_multicast or ip.is_reserved:
            raise ValueError("Destination is not public")
    return host, addresses[0][4][0], parts.path or "/", parts.query


def fetch_html(url):
    host, address, path, query = destination(url)
    client = http.client.HTTPSConnection(host, timeout=8)
    # Keep TLS hostname verification and SNI bound to the original host.
    client._create_connection = lambda *args, **kwargs: socket.create_connection((address, 443), 8)
    try:
        client.request("GET", path + ("?" + query if query else ""), headers={"Accept": "text/html"})
        response = client.getresponse()
        if response.status != 200 or response.headers.get_content_type() != "text/html":
            raise ValueError("Expected a direct HTML response")
        body = response.read(LIMIT + 1)
        if len(body) > LIMIT:
            raise ValueError("Page exceeds size limit")
        return body
    finally:
        client.close()
