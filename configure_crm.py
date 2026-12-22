"""Create a local-only Freqtrade API overlay; never print or commit credentials."""
import json
from pathlib import Path
import secrets

ROOT = Path(__file__).resolve().parent
LOCAL = ROOT/'user_data'/'config.json'


def configure():
    cfg = json.loads(LOCAL.read_text()) if LOCAL.exists() else {}
    api = cfg.setdefault('api_server', {})
    api.update({'enabled': True, 'listen_ip_address': '127.0.0.1',
                'listen_port': 8080, 'verbosity': 'error', 'enable_openapi': False,
                'CORS_origins': ['http://127.0.0.1:3000', 'http://localhost:3000']})
    for key, default in [('username', 'quantlab'), ('password', secrets.token_urlsafe(32)),
                         ('jwt_secret_key', secrets.token_urlsafe(48)),
                         ('ws_token', secrets.token_urlsafe(32))]:
        api.setdefault(key, default)
    LOCAL.write_text(json.dumps(cfg, indent=2), encoding='utf-8')
    print('CRM_API_CONFIGURED loopback:8080 (credentials local only)')


if __name__ == '__main__':
    configure()
