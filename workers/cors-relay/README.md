# BUSHWHACKER Dedicated CORS Relay (Cloudflare Worker)

Lightweight, read-only Cloudflare Worker (fits comfortably within Cloudflare's free tier of 100,000 requests/day) that lets the static GitHub Pages app at `https://veg.github.io/bushwhacker/` fetch public HTTPS sequence alignments, Newick trees, CSV matrices, and `.bwz` archives from servers that do not send `Access-Control-Allow-Origin` headers.

## Security Guardrails

- **Origin-locked:** Only serves `Access-Control-Allow-Origin` to `https://veg.github.io` (configured via `ALLOWED_ORIGINS` in `wrangler.toml`) plus `http://localhost:*` / `http://127.0.0.1:*` for local testing. All other origins receive `403`.
- **Read-only HTTPS:** Only `GET`, `HEAD`, and `OPTIONS` methods and `https://` target URLs are permitted.
- **Zero credential forwarding:** Client `Cookie` and `Authorization` headers are never forwarded; URLs containing embedded `user:pass@` credentials are rejected (`400`).
- **SSRF protection on every redirect hop:** Blocks `localhost`, `.local`, `.internal`, raw IPv6 literals, and private/loopback/link-local/CGNAT IPv4 ranges on both the initial URL and up to 5 redirect hops.
- **Size limit:** Rejects responses larger than `MAX_BYTES` (default `25 MiB`) via both `Content-Length` pre-check (`413`) and a streaming byte-counter `TransformStream`.

## Deploy (2 Minutes)

```bash
cd workers/cors-relay
npx wrangler login
npx wrangler deploy
```

Wrangler will print your deployed Worker URL, e.g.:
```text
https://bushwhacker-cors-relay.<your-subdomain>.workers.dev
```

## Verify Deployment

```bash
# Allowed origin succeeds:
curl -i -H "Origin: https://veg.github.io" \
  "https://bushwhacker-cors-relay.<your-subdomain>.workers.dev/?url=https%3A%2F%2Fraw.githubusercontent.com%2Fveg%2Fbushwhacker%2Fmain%2Fdocs%2Fexamples%2Fbglobin.fasta"

# Disallowed origin is rejected with 403:
curl -i -H "Origin: https://example.com" \
  "https://bushwhacker-cors-relay.<your-subdomain>.workers.dev/?url=https%3A%2F%2Fexample.com"
```

## Connect to `docs/index.html`

Set `DEFAULT_CORS_RELAY_URL` in `docs/index.html` to your deployed endpoint:

```js
const DEFAULT_CORS_RELAY_URL = 'https://bushwhacker-cors-relay.<your-subdomain>.workers.dev/?url={url}';
```

Alternatively, any user can paste their own deployed Worker URL into **Fetch → 3. Remote URL → Optional: Custom CORS proxy prefix** (saved locally in `localStorage`).
