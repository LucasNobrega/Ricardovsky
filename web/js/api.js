// ApiClient (TLD-0015): every request the pages make. A failed one throws an Error with the server's detail and its
// HTTP status (none when the server could not be reached).

// FastAPI error body → text: a string detail, or a validation error's list of {msg}
export const detail = (body) => (Array.isArray(body.detail) ? body.detail.map((x) => x.msg).join("; ") : String(body.detail));

const failure = (text, status, body) => Object.assign(new Error(`${body?.detail ? detail(body) : text} (${status})`), { status });

export class ApiClient {
  async request(method, path, body, init = {}) {
    const r = await fetch(path, {
      method,
      headers: body ? { "Content-Type": "application/json" } : {},
      body: body ? JSON.stringify(body) : undefined,
      ...init,
    });
    if (!r.ok) throw failure(r.statusText, r.status, await r.json().catch(() => null));
    return r.status === 204 ? null : r.json();
  }

  get(path, init) { return this.request("GET", path, undefined, init); }
  post(path, body) { return this.request("POST", path, body); }
  put(path, body) { return this.request("PUT", path, body); }
  patch(path, body) { return this.request("PATCH", path, body); }
  delete(path) { return this.request("DELETE", path); }

  // a result file of a video (pose, objects): null while there is none; past the cache, so a re-run shows on reload
  async file(path) {
    try {
      return await this.get(path, { cache: "no-cache" });
    } catch (e) {
      if (e.status === 404) return null;
      throw e;
    }
  }

  // the file as the raw PUT body (TLD-0007): XMLHttpRequest, since fetch reports no upload progress
  upload(file, onProgress) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("PUT", `/api/videos/upload/${encodeURIComponent(file.name)}`);
      xhr.upload.onprogress = (p) => p.lengthComputable && onProgress(p.loaded / p.total);
      xhr.onload = () => {
        let body = null;
        try { body = JSON.parse(xhr.responseText); } catch {}
        if (xhr.status >= 200 && xhr.status < 300) resolve(body);
        else reject(failure(xhr.statusText, xhr.status, body));
      };
      xhr.onerror = () => reject(new Error("the server could not be reached"));
      xhr.send(file);
    });
  }
}
