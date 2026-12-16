// api.js - thin fetch wrappers for the ChessNet JSON API (see chessnet/web/API.md).
// Every function returns parsed JSON or throws ApiError (AbortError is passed through).

export class ApiError extends Error {
  constructor(message, status) { super(message); this.name = 'ApiError'; this.status = status; }
}

async function request(path, { method = 'GET', body, signal } = {}) {
  let res;
  try {
    res = await fetch(path, {
      method,
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body: body ? JSON.stringify(body) : undefined,
      signal,
    });
  } catch (e) {
    if (e.name === 'AbortError') throw e;
    throw new ApiError(`Cannot reach server (${e.message})`, 0);
  }
  let data = null;
  try { data = await res.json(); } catch { /* non-JSON body */ }
  if (!res.ok) throw new ApiError((data && data.error) || `HTTP ${res.status}`, res.status);
  return data;
}

export const getStatus = () => request('/api/status');
export const getModels = () => request('/api/models');
export const loadModel = (name) => request('/api/load', { method: 'POST', body: { name } });
export const botMove = (payload, signal) => request('/api/move', { method: 'POST', body: payload, signal });
export const analyze = (payload, signal) => request('/api/analyze', { method: 'POST', body: payload, signal });
