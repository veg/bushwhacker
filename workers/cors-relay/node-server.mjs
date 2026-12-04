#!/usr/bin/env node
/**
 * Zero-dependency Node.js (v20+) userspace server wrapper around worker.js.
 *
 * Environment variables:
 *   HOST            Bind address (default: 127.0.0.1)
 *   PORT            Listen port (default: 8847)
 *   ALLOWED_ORIGINS Comma-separated browser origins (default: https://veg.github.io)
 *   MAX_BYTES       Max relayed response size in bytes (default: 26214400 = 25 MiB)
 *   TLS_CERT        Optional path to PEM certificate (enables HTTPS directly)
 *   TLS_KEY         Optional path to PEM private key (enables HTTPS directly)
 */

import fs from 'node:fs';
import http from 'node:http';
import https from 'node:https';
import { Readable } from 'node:stream';
import { handleRelayRequest } from './worker.js';

const HOST = process.env.HOST || '127.0.0.1';
const PORT = parseInt(process.env.PORT || '8847', 10);
const TLS_CERT = process.env.TLS_CERT || '';
const TLS_KEY = process.env.TLS_KEY || '';

const relayEnv = {
  ALLOWED_ORIGINS: process.env.ALLOWED_ORIGINS || 'https://veg.github.io',
  MAX_BYTES: process.env.MAX_BYTES || String(25 * 1024 * 1024)
};

async function onRequest(req, res) {
  try {
    const scheme = TLS_CERT && TLS_KEY ? 'https' : 'http';
    const hostHeader = req.headers.host || `${HOST}:${PORT}`;
    const fullUrl = `${scheme}://${hostHeader}${req.url || '/'}`;

    if (req.url === '/healthz') {
      res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8' });
      res.end(JSON.stringify({ ok: true, service: 'bushwhacker-cors-relay' }));
      return;
    }

    const headers = new Headers();
    for (const [k, v] of Object.entries(req.headers)) {
      if (v === undefined) continue;
      if (Array.isArray(v)) headers.set(k, v.join(', '));
      else headers.set(k, v);
    }

    const webReq = new Request(fullUrl, {
      method: req.method || 'GET',
      headers
    });

    const webResp = await handleRelayRequest(webReq, relayEnv, fetch);
    const outHeaders = {};
    webResp.headers.forEach((v, k) => {
      outHeaders[k] = v;
    });
    res.writeHead(webResp.status, webResp.statusText, outHeaders);

    if (!webResp.body || req.method === 'HEAD') {
      res.end();
      return;
    }

    const nodeStream = Readable.fromWeb(webResp.body);
    nodeStream.on('error', err => {
      if (!res.headersSent) {
        res.writeHead(502, { 'Content-Type': 'application/json; charset=utf-8' });
        res.end(JSON.stringify({ error: err?.message || 'Stream error' }));
      } else {
        res.destroy(err);
      }
    });
    nodeStream.pipe(res);
  } catch (err) {
    if (!res.headersSent) {
      res.writeHead(500, { 'Content-Type': 'application/json; charset=utf-8' });
      res.end(JSON.stringify({ error: err?.message || 'Internal relay error' }));
    } else {
      res.destroy(err);
    }
  }
}

const server =
  TLS_CERT && TLS_KEY
    ? https.createServer({ cert: fs.readFileSync(TLS_CERT), key: fs.readFileSync(TLS_KEY) }, onRequest)
    : http.createServer(onRequest);

server.listen(PORT, HOST, () => {
  const proto = TLS_CERT && TLS_KEY ? 'https' : 'http';
  console.log(
    `[bushwhacker-cors-relay] listening on ${proto}://${HOST}:${PORT} (ALLOWED_ORIGINS=${relayEnv.ALLOWED_ORIGINS}, MAX_BYTES=${relayEnv.MAX_BYTES})`
  );
});
