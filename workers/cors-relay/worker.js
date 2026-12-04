/**
 * BUSHWHACKER Dedicated CORS Relay (Cloudflare Worker)
 *
 * Strictly scoped read-only relay for public HTTPS alignment/tree files:
 *  - Origin-locked to https://veg.github.io (plus localhost dev origins)
 *  - GET / HEAD / OPTIONS only
 *  - HTTPS target URLs only; rejects credentials & private/loopback hosts
 *  - Validates every redirect hop (max 5 redirects)
 *  - Strips client Cookie / Authorization headers
 *  - Enforces strict response byte cap (default 25 MiB)
 */

const DEFAULT_ALLOWED_ORIGINS = ['https://veg.github.io'];
const DEFAULT_MAX_BYTES = 25 * 1024 * 1024; // 25 MiB
const MAX_REDIRECTS = 5;

function parseAllowedOrigins(env) {
  const raw = env && typeof env.ALLOWED_ORIGINS === 'string' ? env.ALLOWED_ORIGINS : '';
  const list = raw
    .split(',')
    .map(s => s.trim().replace(/\/+$/, ''))
    .filter(Boolean);
  return list.length > 0 ? list : DEFAULT_ALLOWED_ORIGINS;
}

function isOriginAllowed(origin, env) {
  if (!origin) return false;
  const clean = origin.replace(/\/+$/, '');
  const allowed = parseAllowedOrigins(env);
  if (allowed.includes(clean)) return true;
  // Allow local development / automated Playwright verification
  if (/^http:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/i.test(clean)) return true;
  return false;
}

function corsHeaders(origin) {
  const h = new Headers();
  if (origin) {
    h.set('Access-Control-Allow-Origin', origin);
    h.set('Vary', 'Origin');
  }
  h.set('Access-Control-Allow-Methods', 'GET, HEAD, OPTIONS');
  h.set('Access-Control-Allow-Headers', 'Accept, Range');
  h.set('Access-Control-Max-Age', '86400');
  h.set('X-Content-Type-Options', 'nosniff');
  return h;
}

function jsonError(status, message, origin) {
  const h = corsHeaders(origin);
  h.set('Content-Type', 'application/json; charset=utf-8');
  return new Response(JSON.stringify({ error: message }), { status, headers: h });
}

function isPrivateOrBlockedHost(hostname) {
  const host = (hostname || '').toLowerCase().replace(/\.$/, '');
  if (!host) return true;
  if (
    host === 'localhost' ||
    host.endsWith('.localhost') ||
    host.endsWith('.local') ||
    host.endsWith('.internal') ||
    host === 'metadata.google.internal'
  ) {
    return true;
  }

  // Block raw IPv6 literals (loopback [::1], ULA fc00::/7, link-local fe80::/10, IPv4-mapped)
  if (host.startsWith('[') || host.includes(':')) {
    return true;
  }

  // Block integer / hex / octal IPv4 encodings (e.g. 2130706433, 0x7f000001)
  if (/^(0x[0-9a-f]+|\d+)$/i.test(host)) {
    return true;
  }

  // Block private, loopback, link-local, CGNAT, and reserved IPv4 addresses
  const ipv4 = host.match(/^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/);
  if (ipv4) {
    const [a, b, c, d] = ipv4.slice(1).map(n => parseInt(n, 10));
    if (a > 255 || b > 255 || c > 255 || d > 255) return true;
    if (a === 0 || a === 10 || a === 127) return true;
    if (a === 169 && b === 254) return true;
    if (a === 172 && b >= 16 && b <= 31) return true;
    if (a === 192 && b === 168) return true;
    if (a === 100 && b >= 64 && b <= 127) return true;
    if (a >= 224) return true;
  }

  return false;
}

export function validateTargetUrl(rawUrl) {
  if (!rawUrl || typeof rawUrl !== 'string') {
    return { ok: false, status: 400, error: 'Missing required ?url= parameter.' };
  }
  let parsed;
  try {
    parsed = new URL(rawUrl);
  } catch (_) {
    return { ok: false, status: 400, error: 'Invalid URL syntax.' };
  }
  if (parsed.protocol !== 'https:') {
    return { ok: false, status: 400, error: 'Only https:// target URLs are permitted.' };
  }
  if (parsed.username || parsed.password) {
    return { ok: false, status: 400, error: 'URLs with embedded credentials are not permitted.' };
  }
  if (isPrivateOrBlockedHost(parsed.hostname)) {
    return { ok: false, status: 403, error: 'Target host is blocked by private-network policy.' };
  }
  return { ok: true, url: parsed.toString() };
}

async function fetchWithValidatedRedirects(initialUrl, method, fetchImpl = fetch) {
  let currentUrl = initialUrl;
  for (let hop = 0; hop <= MAX_REDIRECTS; hop++) {
    const check = validateTargetUrl(currentUrl);
    if (!check.ok) {
      return { ok: false, status: check.status, error: check.error };
    }
    const upstream = await fetchImpl(check.url, {
      method,
      redirect: 'manual',
      headers: {
        'User-Agent': 'Bushwhacker-CORS-Relay/1.0 (+https://veg.github.io/bushwhacker/)',
        'Accept': 'text/plain, application/octet-stream, application/json, */*;q=0.8'
      }
    });

    if (upstream.status >= 300 && upstream.status < 400) {
      const loc = upstream.headers.get('location');
      if (!loc) return { ok: true, response: upstream };
      if (hop === MAX_REDIRECTS) {
        return { ok: false, status: 502, error: 'Too many redirects from upstream server.' };
      }
      try {
        currentUrl = new URL(loc, check.url).toString();
      } catch (_) {
        return { ok: false, status: 502, error: 'Malformed redirect location from upstream server.' };
      }
      continue;
    }

    return { ok: true, response: upstream };
  }
  return { ok: false, status: 502, error: 'Redirect limit exceeded.' };
}

function createSizeLimitedBody(readable, maxBytes) {
  if (!readable) return null;
  let received = 0;
  const limiter = new TransformStream({
    transform(chunk, controller) {
      received += chunk.byteLength || chunk.length || 0;
      if (received > maxBytes) {
        controller.error(new Error(`Response exceeded ${maxBytes} byte limit.`));
        return;
      }
      controller.enqueue(chunk);
    }
  });
  return readable.pipeThrough(limiter);
}

export async function handleRelayRequest(request, env = {}, fetchImpl = fetch) {
  const origin = request.headers.get('Origin') || '';
  if (!isOriginAllowed(origin, env)) {
    return jsonError(403, 'Origin not permitted by BUSHWHACKER CORS relay.', '');
  }

  if (request.method === 'OPTIONS') {
    return new Response(null, { status: 204, headers: corsHeaders(origin) });
  }

  if (request.method !== 'GET' && request.method !== 'HEAD') {
    return jsonError(405, 'Only GET and HEAD methods are supported.', origin);
  }

  const reqUrl = new URL(request.url);
  const targetParam = reqUrl.searchParams.get('url');
  const maxBytes = Math.max(
    1024,
    parseInt(env && env.MAX_BYTES ? String(env.MAX_BYTES) : String(DEFAULT_MAX_BYTES), 10) || DEFAULT_MAX_BYTES
  );

  const check = validateTargetUrl(targetParam);
  if (!check.ok) {
    return jsonError(check.status, check.error, origin);
  }

  let result;
  try {
    result = await fetchWithValidatedRedirects(check.url, request.method, fetchImpl);
  } catch (err) {
    return jsonError(502, `Upstream fetch failed: ${err && err.message ? err.message : String(err)}`, origin);
  }
  if (!result.ok) {
    return jsonError(result.status, result.error, origin);
  }

  const upstream = result.response;
  const contentLen = parseInt(upstream.headers.get('content-length') || '0', 10);
  if (Number.isFinite(contentLen) && contentLen > maxBytes) {
    return jsonError(413, `Remote file (${contentLen} bytes) exceeds ${maxBytes}-byte relay limit.`, origin);
  }

  const outHeaders = corsHeaders(origin);
  const ct = upstream.headers.get('content-type');
  if (ct) outHeaders.set('Content-Type', ct);
  const cd = upstream.headers.get('content-disposition');
  if (cd) outHeaders.set('Content-Disposition', cd);
  // Do NOT forward upstream Content-Length: fetch() transparently decompresses
  // gzip/br bodies while keeping the compressed Content-Length header, which
  // would otherwise truncate the response body in Node/HTTP framing.
  outHeaders.set('Cache-Control', 'public, max-age=300');

  const body = request.method === 'HEAD' ? null : createSizeLimitedBody(upstream.body, maxBytes);
  return new Response(body, {
    status: upstream.status,
    statusText: upstream.statusText,
    headers: outHeaders
  });
}

export default {
  async fetch(request, env) {
    return handleRelayRequest(request, env, fetch);
  }
};
