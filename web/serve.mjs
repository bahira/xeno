// serve.mjs — tiny static server with correct JS/WASM/HDAL mimes (Windows registry mime issues)
import http from 'http';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const mime = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.wasm': 'application/wasm',
  '.wgsl': 'text/plain; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.xv7': 'application/octet-stream',
};

const root = fs.realpathSync(path.resolve(path.dirname(fileURLToPath(import.meta.url))));
const rootPrefix = root.endsWith(path.sep) ? root : root + path.sep;
const port = Number(process.env.PORT || 8124);
const host = process.env.HOST || '127.0.0.1';

const server = http.createServer((req, res) => {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  let rawPath;
  try {
    rawPath = decodeURIComponent((req.url || '/').split('?')[0]);
  } catch {
    res.writeHead(400, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('bad request');
    return;
  }
  if (rawPath.includes('\0')) {
    res.writeHead(400, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('bad request');
    return;
  }
  const rel = rawPath.replace(/^[/\\]+/, '');
  let candidate = path.resolve(root, rel);
  if (rawPath.endsWith('/') || rawPath.endsWith('\\')) {
    candidate = path.resolve(candidate, 'index.html');
  }
  if (candidate !== root && !candidate.startsWith(rootPrefix)) {
    res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('forbidden');
    return;
  }
  fs.realpath(candidate, (re, realPath) => {
    if (re) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('nf');
      return;
    }
    if (realPath !== root && !realPath.startsWith(rootPrefix)) {
      res.writeHead(403, { 'Content-Type': 'text/plain; charset=utf-8' });
      res.end('forbidden');
      return;
    }
    fs.stat(realPath, (se, st) => {
      if (se || !st.isFile()) {
        res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
        res.end('nf');
        return;
      }
      fs.readFile(realPath, (e, d) => {
        if (e) {
          res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
          res.end('nf');
          return;
        }
        res.writeHead(200, {
          'Content-Type': mime[path.extname(realPath).toLowerCase()] || 'application/octet-stream',
        });
        res.end(d);
      });
    });
  });
});

server.listen(port, host, () => console.log(`serving ${root} on http://${host}:${port}`));
