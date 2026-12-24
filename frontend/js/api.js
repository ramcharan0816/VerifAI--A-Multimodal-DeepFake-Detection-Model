// Set the API host in index.html's verifai-api-origin meta tag for each deployment.
const IS_LOCAL_VERIFAI = ['localhost', '127.0.0.1'].includes(window.location.hostname);
const CONFIGURED_API_ORIGIN = window.VERIFAI_API_ORIGIN || document.querySelector('meta[name="verifai-api-origin"]')?.content || '';
const VERIFAI_API_ORIGIN = (IS_LOCAL_VERIFAI ? '' : CONFIGURED_API_ORIGIN).replace(/\/+$/, '');
window.verifaiApiConfigured = IS_LOCAL_VERIFAI || Boolean(CONFIGURED_API_ORIGIN.trim());
window.verifaiApiOrigin = VERIFAI_API_ORIGIN || window.location.origin;
window.apiUrl = (path) => `${VERIFAI_API_ORIGIN}${path.startsWith('/') ? path : `/${path}`}`;
window.mediaUrl = (path) => path && path.startsWith('/uploads/') ? window.apiUrl(path) : path;
window.apiJson = async (response) => {
  const body = await response.text();
  try {
    return JSON.parse(body);
  } catch {
    if (!window.verifaiApiConfigured) {
      throw new Error('The deployed frontend has no FastAPI URL configured. Set the verifai-api-origin meta tag in frontend/index.html to your Render service URL, then redeploy Vercel.');
    }
    if ([502, 503, 504].includes(response.status)) {
      throw new Error(`The detection service returned HTTP ${response.status}. It may still be starting; wait a moment and try again.`);
    }
    throw new Error(`The detection API returned a non-JSON response (HTTP ${response.status}). Check the backend service status and logs.`);
  }
};

window.waitForApiReady = async (signal, onStatus) => {
  const deadline = Date.now() + 90000;
  let delay = 2000;
  let networkFailures = 0;

  while (Date.now() < deadline) {
    if (signal?.aborted) throw new DOMException('Analysis cancelled', 'AbortError');
    onStatus?.('Waking the detection service and loading its model...');

    try {
      const response = await fetch(apiUrl('/api/health'), { signal });
      if (response.ok) {
        const health = await apiJson(response);
        if (health.status === 'healthy') {
          networkFailures = 0;
          return health;
        }
      } else if (![502, 503, 504].includes(response.status)) {
        throw new Error(`Detection service health check failed (HTTP ${response.status}).`);
      }
    } catch (error) {
      if (error.name === 'AbortError') throw error;
      if (error instanceof TypeError) {
        networkFailures += 1;
        if (networkFailures >= 3) {
          throw new Error(`Can't reach the VerifAI API at ${window.verifaiApiOrigin}. Check the backend URL, deployment, and CORS settings.`);
        }
      } else if (!/non-JSON response \(HTTP 50[234]\)/.test(error.message)) {
        throw error;
      }
    }

    await new Promise((resolve, reject) => {
      const onAbort = () => {
        clearTimeout(timer);
        reject(new DOMException('Analysis cancelled', 'AbortError'));
      };
      const timer = setTimeout(() => {
        signal?.removeEventListener('abort', onAbort);
        resolve();
      }, delay);
      signal?.addEventListener('abort', onAbort, { once: true });
    });
    delay = Math.min(Math.round(delay * 1.5), 8000);
  }

  throw new Error('The detection service is still starting after 90 seconds. Please try again shortly.');
};

window.authValue = (key) => sessionStorage.getItem(key) || localStorage.getItem(key) || '';
window.authToken = () => window.authValue('verifai_auth_token');
window.authStorage = () => localStorage.getItem('verifai_auth_token') ? localStorage : sessionStorage;
window.storeAuthSession = (data, remember) => {
  const destination = remember ? localStorage : sessionStorage;
  const other = remember ? sessionStorage : localStorage;
  other.removeItem('verifai_auth_token');
  other.removeItem('verifai_user');
  destination.setItem('verifai_auth_token', data.token);
  destination.setItem('verifai_user', JSON.stringify(data.user));
};
window.clearAuthSession = () => {
  ['verifai_auth_token', 'verifai_user'].forEach(key => {
    localStorage.removeItem(key);
    sessionStorage.removeItem(key);
  });
};
window.apiFetch = (url, options = {}) => {
  const headers = new Headers(options.headers || {});
  const token = window.authToken();
  if (token) headers.set('Authorization', `Bearer ${token}`);
  return fetch(url, { ...options, headers }).then(response => {
    const pathname = new URL(url, window.location.href).pathname;
    if (response.status === 401 && pathname.startsWith('/api/') && !['/api/auth/login', '/api/auth/register'].includes(pathname)) {
      window.dispatchEvent(new Event('verifai-auth-required'));
    }
    return response;
  });
};
