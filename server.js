const http = require("node:http");
const fs = require("node:fs");
const path = require("node:path");
const zlib = require("node:zlib");

const ROOT = __dirname;
const JS_CODE = fs.readFileSync(path.join(ROOT, "langid_micro.js"), "utf8").trim();
const PY_CODE = fs.readFileSync(path.join(ROOT, "langid_micro.py"), "utf8").trim();
const JS_BYTES = Buffer.byteLength(JS_CODE, "utf8");
const PY_BYTES = Buffer.byteLength(PY_CODE, "utf8");

// Load the literal 499-byte detector function `L` into a clean scope
const detectFn = new Function(`${JS_CODE}; return L;`)();

const INDEX_HTML = fs.readFileSync(path.join(ROOT, "index.html"), "utf8");
const HELDOUT_RAW = fs.readFileSync(path.join(ROOT, "data", "heldout_2368.json"));
const HELDOUT_GZIP = zlib.gzipSync(HELDOUT_RAW);

function sendJson(res, status, obj) {
  const body = JSON.stringify(obj);
  res.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Access-Control-Allow-Origin": "*",
    "Cache-Control": "no-store",
  });
  res.end(body);
}

const server = http.createServer((req, res) => {
  const url = new URL(req.url || "/", "http://localhost");
  const pathname = url.pathname;

  if (req.method === "OPTIONS") {
    res.writeHead(204, {
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type",
    });
    return res.end();
  }

  if (pathname === "/api/health") {
    return sendJson(res, 200, { ok: true, jsBytes: JS_BYTES, pyBytes: PY_BYTES });
  }

  if (pathname === "/api/code") {
    return sendJson(res, 200, {
      jsCode: JS_CODE,
      jsBytes: JS_BYTES,
      pyCode: PY_CODE,
      pyBytes: PY_BYTES,
    });
  }

  if (pathname === "/api/testset") {
    const acceptEnc = req.headers["accept-encoding"] || "";
    if (acceptEnc.includes("gzip")) {
      res.writeHead(200, {
        "Content-Type": "application/json; charset=utf-8",
        "Content-Encoding": "gzip",
        "Cache-Control": "public, max-age=3600",
      });
      return res.end(HELDOUT_GZIP);
    }
    res.writeHead(200, {
      "Content-Type": "application/json; charset=utf-8",
      "Cache-Control": "public, max-age=3600",
    });
    return res.end(HELDOUT_RAW);
  }

  if (pathname === "/api/detect") {
    if (req.method === "GET") {
      const text = url.searchParams.get("q") || url.searchParams.get("text") || "";
      const t0 = performance.now();
      const lang = detectFn(text);
      const us = Number(((performance.now() - t0) * 1000).toFixed(2));
      return sendJson(res, 200, { lang, text, latencyUs: us, detectorBytes: JS_BYTES });
    }
    if (req.method === "POST") {
      let raw = "";
      req.on("data", chunk => {
        if (raw.length < 65536) raw += chunk;
      });
      req.on("end", () => {
        try {
          const parsed = raw ? JSON.parse(raw) : {};
          const text = String(parsed.text ?? parsed.q ?? "");
          const t0 = performance.now();
          const lang = detectFn(text);
          const us = Number(((performance.now() - t0) * 1000).toFixed(2));
          return sendJson(res, 200, { lang, text, latencyUs: us, detectorBytes: JS_BYTES });
        } catch (e) {
          return sendJson(res, 400, { error: "Invalid JSON body" });
        }
      });
      return;
    }
  }

  if (pathname === "/" || pathname === "/index.html") {
    res.writeHead(200, {
      "Content-Type": "text/html; charset=utf-8",
      "Cache-Control": "no-cache",
    });
    return res.end(INDEX_HTML);
  }

  res.writeHead(404, { "Content-Type": "text/plain; charset=utf-8" });
  res.end("Not Found");
});

const port = Number(process.env.PORT) || 8080;
const host = process.env.K_SERVICE ? "0.0.0.0" : "127.0.0.1";
server.listen(port, host, () => {
  console.log(`micro-langid listening at http://localhost:${port}`);
});
