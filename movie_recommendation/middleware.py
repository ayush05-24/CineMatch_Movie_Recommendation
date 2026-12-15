"""
Security response headers middleware (CSP and Permissions-Policy).
"""

from __future__ import annotations

from django.conf import settings


class SecurityHeadersMiddleware:
    """Attach Content-Security-Policy and Permissions-Policy headers to all HTTP responses."""

    def __init__(self, get_response):
        self.get_response = get_response
        self.csp_policy = (
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com; "
            "img-src 'self' https://image.tmdb.org data:; "
            "connect-src 'self'; "
            "frame-ancestors 'none'; "
            "base-uri 'self'; "
            "form-action 'self'"
        )
        self.permissions_policy = (
            "accelerometer=(), camera=(), geolocation=(), gyroscope=(), "
            "magnetometer=(), microphone=(), payment=(), usb=()"
        )

    def __call__(self, request):
        response = self.get_response(request)
        if not response.has_header("Content-Security-Policy"):
            response["Content-Security-Policy"] = getattr(
                settings, "CSP_POLICY", self.csp_policy
            )
        if not response.has_header("Permissions-Policy"):
            response["Permissions-Policy"] = self.permissions_policy
        return response
