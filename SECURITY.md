# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| 3.x (`main`) | Yes |
| 2.x and earlier | No (legacy pickle-based artifacts) |

## Implemented Security Controls

- **Fail-Safe Production Configuration:** `DEBUG` defaults to `False`, and application startup fails closed (`ImproperlyConfigured`) if `SECRET_KEY` is missing or uses an `django-insecure-` value in production.
- **Transport & Proxy Security:** `SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")`, `SECURE_SSL_REDIRECT`, `SECURE_HSTS_SECONDS = 31536000` (with subdomains and preload), `HttpOnly` and `SameSite=Lax` cookies.
- **Strict Content Security Policy & Headers:** Zero `'unsafe-inline'` scripts or styles via `SecurityHeadersMiddleware` (`Content-Security-Policy`, `Permissions-Policy`), `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, and `Referrer-Policy: strict-origin-when-cross-origin`.
- **XSS & URL Injection Prevention:** All DOM rendering uses `textContent` / `createElement` (no `innerHTML` sinks); external TMDB poster/backdrop paths, IMDb IDs, and Google search links undergo strict regex/URL encoding validation.
- **Safe ML Serialization:** v3+ eliminates Python `pickle` deserialization completely (`allow_pickle=False` NumPy/mmap arrays including `core_embeddings_int8.npy`, `pq_codes.npy`, and `mood_proj.npz`, JSON TF-IDF vocabularies, and read-only SQLite FTS5/B-Tree indexes), verified with SHA-256 checksums in `manifest.json` (`schema_version: 4`) and TarSlip-guarded archive extraction (`training/fetch_catalog.py`).
- **Rate Limiting & SafeSearch:** Anonymous DRF throttling (`120/min` general, `90/min` search, `45/min` recommendations) and SafeSearch default (`adult=False`) during catalog ingestion.
- **Sanitized Error Responses:** `/api/health/` and `/api/model-status/` suppress internal exception details and filesystem paths when `DEBUG=False`.

## Reporting a Vulnerability

Please open a private security advisory on GitHub or email the maintainer (`ayushranjan014@gmail.com`) with reproduction steps and impact details. Do not disclose active exploits publicly before a patch is available.
