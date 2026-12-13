"""Accounts: passwords, browser sessions, and OAuth 2 for the editor.

Passwords are stored as PBKDF2-SHA256 with a random salt. A browser session
is a random cookie token (HttpOnly, SameSite=Lax) that lives 30 days. The
editor logs in the way it logs in to openstreetmap.org: OAuth 2 with PKCE,
so iD never sees a password; the server only accepts an authorisation code
together with the verifier whose SHA-256 the editor committed to first.

Editing needs a confirmed e-mail address: a new account gets a link by mail
(mail.py) and may look around, but not edit, until it opens it. A new address
in the settings counts only once confirmed the same way. A forgotten password
is reset with a link mailed to the account's address. Accounts from before
e-mail confirmation count as confirmed.
"""
import base64, hashlib, hmac, re, secrets, time

import osmdb

ITERATIONS = 240_000
SESSION_DAYS = 30
RESET_HOURS = 1          # a reset link sent by mail
CONFIRM_HOURS = 48       # a link to confirm an e-mail address
NAME_RE = re.compile(r'^[^\s/@<>&"\'?#%][^/<>&"\'?#%]{1,38}[^\s/<>&"\'?#%]$')
EMAIL_RE = re.compile(r'^[^@\s]+@[^@\s]+\.[^@\s]+$')


def hash_password(pw):
    salt = secrets.token_bytes(16)
    h = hashlib.pbkdf2_hmac('sha256', pw.encode(), salt, ITERATIONS)
    return f'pbkdf2_sha256${ITERATIONS}${base64.b64encode(salt).decode()}${base64.b64encode(h).decode()}'


def check_password(pw, stored):
    try:
        _, it, salt, h = stored.split('$')
        got = hashlib.pbkdf2_hmac('sha256', pw.encode(), base64.b64decode(salt), int(it))
        return hmac.compare_digest(got, base64.b64decode(h))
    except (ValueError, AttributeError):
        return False


def user_by(db, **kw):
    (col, val), = kw.items()
    if col in ('display_name', 'email'):
        row = db.execute(f'SELECT * FROM users WHERE lower({col}) = lower(?)', (val,)).fetchone()
    else:
        row = db.execute('SELECT * FROM users WHERE id = ?', (val,)).fetchone()
    if not row: return None
    cols = [c[0] for c in db.execute('SELECT * FROM users LIMIT 0').description]
    return dict(zip(cols, row))


def register(db, name, email, pw):
    """Creates an account; returns (user, None) or (None, error message).
    The first person to register becomes an administrator."""
    name = name.strip(); email = email.strip()
    if not NAME_RE.match(name):
        return None, 'Choose a display name of 3 to 40 characters, without / < > & " \' ? # % or spaces at either end.'
    if not EMAIL_RE.match(email): return None, 'That does not look like an email address.'
    if len(pw) < 8: return None, 'Choose a password of at least 8 characters.'
    if user_by(db, display_name=name): return None, 'That display name is taken.'
    if user_by(db, email=email): return None, 'There is already an account with that email address.'
    first = not db.execute('SELECT 1 FROM users WHERE pass_hash IS NOT NULL LIMIT 1').fetchone()
    cur = db.execute('INSERT INTO users (display_name, email, pass_hash, created, role) VALUES (?,?,?,?,?)',
                     (name, email, hash_password(pw), osmdb.now(), 'admin' if first else 'user'))
    return user_by(db, id=cur.lastrowid), None


def login(db, name_or_email, pw):
    u = user_by(db, email=name_or_email) if '@' in name_or_email else user_by(db, display_name=name_or_email)
    if not u or not u['pass_hash'] or not check_password(pw, u['pass_hash']):
        return None, 'Wrong display name, email or password.'
    if u['status'] != 'active': return None, 'This account is suspended.'
    return u, None


def new_session(db, user_id):
    token, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(24)
    db.execute('INSERT INTO sessions VALUES (?,?,?,?,?)', (token, user_id, csrf, osmdb.now(), time.time() + SESSION_DAYS * 86400))
    return token


def session(db, token):
    """(user, csrf token) of a live session, or (None, None)."""
    if not token: return None, None
    row = db.execute('SELECT user_id, csrf, expires FROM sessions WHERE token = ?', (token,)).fetchone()
    if not row or row[2] < time.time(): return None, None
    u = user_by(db, id=row[0])
    if not u or u['status'] != 'active': return None, None
    return u, row[1]


def end_session(db, token):
    db.execute('DELETE FROM access_tokens WHERE session = ?', (token,))
    db.execute('DELETE FROM sessions WHERE token = ?', (token,))


def session_token(db, session_token_, user_id):
    """An API token for the editor on this page, tied to the browser session
    (logging out of the site logs the editor out too)."""
    row = db.execute('SELECT token FROM access_tokens WHERE session = ?', (session_token_,)).fetchone()
    if row: return row[0]
    tok = secrets.token_urlsafe(32)
    db.execute('INSERT INTO access_tokens VALUES (?,?,?,?,?,?)', (tok, user_id, 'opengtamap-web', 'read_prefs write_api', osmdb.now(), session_token_))
    return tok


def new_code(db, user_id, client_id, redirect_uri, challenge, method, scope):
    code = secrets.token_urlsafe(24)
    db.execute('INSERT INTO oauth_codes VALUES (?,?,?,?,?,?,?,?)',
               (code, user_id, client_id, redirect_uri, challenge, method, scope, time.time() + 600))
    return code


def redeem_code(db, code, redirect_uri, verifier):
    """The access token for an authorisation code, or None."""
    row = db.execute('SELECT user_id, client_id, redirect_uri, challenge, method, scope, expires FROM oauth_codes WHERE code = ?', (code,)).fetchone()
    db.execute('DELETE FROM oauth_codes WHERE code = ?', (code,))
    if not row or row[6] < time.time(): return None
    user_id, client_id, ru, challenge, method, scope, _ = row
    if redirect_uri and ru and redirect_uri != ru: return None
    if challenge:
        if not verifier: return None
        if method == 'S256':
            got = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b'=').decode()
        else:
            got = verifier
        if not hmac.compare_digest(got, challenge): return None
    tok = secrets.token_urlsafe(32)
    db.execute('INSERT INTO access_tokens VALUES (?,?,?,?,?,NULL)', (tok, user_id, client_id, scope, osmdb.now()))
    return tok


def new_reset(db, user_id, hours=24, email=None):
    """A one-time link token to set a password: mailed to the account's
    address (email, from the "forgot password" form) or handed out by an
    administrator (admin.py reset-link, for an account without an address)."""
    tok = secrets.token_urlsafe(32)
    db.execute('INSERT INTO password_resets (token, user_id, expires, email) VALUES (?,?,?,?)',
               (tok, user_id, time.time() + hours * 3600, email))
    return tok


def recent_reset(db, user_id, seconds):
    """Whether a reset link was mailed to the account in the last seconds."""
    return bool(db.execute('SELECT 1 FROM password_resets WHERE user_id = ? AND email IS NOT NULL AND expires - ? > ?',
                           (user_id, RESET_HOURS * 3600, time.time() - seconds)).fetchone())


def reset_user(db, token):
    row = db.execute('SELECT user_id, expires FROM password_resets WHERE token = ?', (token,)).fetchone()
    if not row or row[1] < time.time(): return None
    u = user_by(db, id=row[0])
    return u if u and u['status'] == 'active' and u['role'] != 'system' else None


def use_reset(db, token, pw):
    """Sets the password; returns (user, None) or (None, error)."""
    u = reset_user(db, token)
    if not u: return None, 'This link has expired or was already used.'
    if len(pw) < 8: return None, 'Choose a password of at least 8 characters.'
    mailed = db.execute('SELECT email FROM password_resets WHERE token = ?', (token,)).fetchone()[0]
    db.execute('UPDATE users SET pass_hash = ? WHERE id = ?', (hash_password(pw), u['id']))
    if mailed and u['email'] and mailed.lower() == u['email'].lower():
        # the link came by mail to this address: that confirms it
        db.execute('UPDATE users SET email_verified = 1 WHERE id = ?', (u['id'],))
    db.execute('DELETE FROM password_resets WHERE user_id = ?', (u['id'],))
    db.execute('DELETE FROM sessions WHERE user_id = ?', (u['id'],))
    db.execute('DELETE FROM access_tokens WHERE user_id = ?', (u['id'],))
    return user_by(db, id=u['id']), None


def new_email_token(db, user_id, email):
    """A link token that confirms email as the account's address."""
    tok = secrets.token_urlsafe(32)
    db.execute('INSERT INTO email_tokens VALUES (?,?,?,?)', (tok, user_id, email, time.time() + CONFIRM_HOURS * 3600))
    return tok


def recent_email_token(db, user_id, seconds):
    """Whether a confirmation link was sent to the account in the last seconds."""
    return bool(db.execute('SELECT 1 FROM email_tokens WHERE user_id = ? AND expires - ? > ?',
                           (user_id, CONFIRM_HOURS * 3600, time.time() - seconds)).fetchone())


def pending_email(db, user_id):
    """The address waiting to be confirmed, if it differs from the account's."""
    row = db.execute('SELECT email FROM email_tokens WHERE user_id = ? AND expires > ? ORDER BY expires DESC LIMIT 1',
                     (user_id, time.time())).fetchone()
    return row[0] if row else None


def use_email_token(db, token):
    """Confirms the address of a link; returns (user, previous address, None)
    or (None, None, error)."""
    row = db.execute('SELECT user_id, email, expires FROM email_tokens WHERE token = ?', (token,)).fetchone()
    if not row or row[2] < time.time(): return None, None, 'This link has expired or was already used.'
    u = user_by(db, id=row[0])
    if not u or u['status'] != 'active' or u['role'] == 'system':
        return None, None, 'This link has expired or was already used.'
    other = user_by(db, email=row[1])
    if other and other['id'] != u['id']:
        return None, None, 'Another account uses this e-mail address by now.'
    db.execute('UPDATE users SET email = ?, email_verified = 1 WHERE id = ?', (row[1], u['id']))
    db.execute('DELETE FROM email_tokens WHERE user_id = ?', (u['id'],))
    return user_by(db, id=u['id']), u['email'], None


def can_edit(u):
    """Editing needs a confirmed e-mail address."""
    return bool(u and u.get('email_verified'))


def token_user(db, token):
    if not token: return None
    row = db.execute('SELECT user_id FROM access_tokens WHERE token = ?', (token,)).fetchone()
    if not row: return None
    u = user_by(db, id=row[0])
    return u if u and u['status'] == 'active' else None


def revoke_token(db, token):
    db.execute('DELETE FROM access_tokens WHERE token = ?', (token,))
