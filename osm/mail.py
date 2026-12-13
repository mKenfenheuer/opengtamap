"""E-mail from the site: account confirmation, password resets and notices.

Mail goes out over SMTP with STARTTLS. Server, account and addresses come
from a JSON file (OGM_MAIL_CONFIG; keys host, port, user, password, from,
reply_to), and each can be overridden by OGM_SMTP_HOST, OGM_SMTP_PORT,
OGM_SMTP_USER, OGM_SMTP_PASSWORD, OGM_MAIL_FROM and OGM_MAIL_REPLY_TO.
Nothing here retries a failed send: mail servers lock out an address after
a few failed logins.

Sending happens in one background thread, never in the request: a slow
or failing server only shows up in the log. Without a server and password
(local development) nothing is sent and the whole mail is logged instead,
links included.

opengtamap.org has no mailbox: replies go to reply_to, and without one
every mail says where to write instead.
"""
import json, os, queue, smtplib, ssl, sys, threading
from email.message import EmailMessage
from email.utils import formatdate, make_msgid


def _config():
    c = {}
    f = os.environ.get('OGM_MAIL_CONFIG')
    if f:
        try:
            with open(f) as fh: c = json.load(fh)
        except (OSError, ValueError):
            c = {}
    env = lambda k, key, d='': os.environ.get(k) or c.get(key) or d
    return (env('OGM_SMTP_HOST', 'host'), int(env('OGM_SMTP_PORT', 'port', 587)), env('OGM_SMTP_USER', 'user'),
            env('OGM_SMTP_PASSWORD', 'password'), env('OGM_MAIL_FROM', 'from', 'OpenGTAMap <noreply@opengtamap.org>'),
            env('OGM_MAIL_REPLY_TO', 'reply_to'))


HOST, PORT, USER, PASSWORD, FROM, REPLY_TO = _config()
TIMEOUT = 30

_queue = queue.Queue()
_worker = None
_start = threading.Lock()


def log(*a):
    print('mail:', *a, file=sys.stderr, flush=True)


def masked(addr):
    """An address as the log shows it: m…@example.org."""
    local, _, domain = (addr or '').partition('@')
    return f'{local[:1]}…@{domain}'


def message(to, subject, text):
    msg = EmailMessage()
    msg['From'] = FROM
    msg['To'] = to
    msg['Subject'] = subject
    msg['Date'] = formatdate(localtime=False)
    msg['Message-ID'] = make_msgid(domain='opengtamap.org')
    if REPLY_TO: msg['Reply-To'] = REPLY_TO
    msg.set_content(text)
    return msg


def deliver(msg):
    """Sends one message now; returns None or the error as text."""
    if not (HOST and PASSWORD):
        log(f'not sent (no mail server configured), this is the mail:\n{msg}')
        return None
    try:
        with smtplib.SMTP(HOST, PORT, timeout=TIMEOUT) as s:
            s.starttls(context=ssl.create_default_context())
            s.login(USER, PASSWORD)
            s.send_message(msg)
        log(f'sent "{msg["Subject"]}" to {masked(msg["To"])}')
        return None
    except (smtplib.SMTPException, OSError) as e:
        # the reply text of the server, never the password
        err = f'{type(e).__name__}: {e}'
        log(f'FAILED "{msg["Subject"]}" to {masked(msg["To"])}: {err}')
        return err


def _run():
    while True:
        msg = _queue.get()
        try: deliver(msg)
        except Exception as e: log(f'FAILED: {type(e).__name__}: {e}')
        finally: _queue.task_done()


def send(to, subject, text):
    """Queues a mail; returns at once."""
    global _worker
    with _start:
        if not _worker:
            _worker = threading.Thread(target=_run, name='mail', daemon=True)
            _worker.start()
    _queue.put(message(to, subject, text))


FOOTER = '''
--
OpenGTAMap, the open map of Leonida: https://opengtamap.org
''' + (f'Questions? Reply to this mail ({REPLY_TO}) or see https://opengtamap.org/contact\n' if REPLY_TO else
       'This address does not receive replies. To reach us, see https://opengtamap.org/contact\n')


def confirm_text(name, link, new_address=False):
    what = 'your new e-mail address' if new_address else 'your e-mail address'
    return f'''Hello {name},

please confirm {what} for your OpenGTAMap account by opening this link:

{link}

The link works for 48 hours. Once confirmed, you can edit the map.

If you did not ask for this, ignore this mail; nothing changes.
{FOOTER}'''


def reset_text(name, link):
    return f'''Hello {name},

someone asked to reset the password of your OpenGTAMap account. To choose a new password, open this link:

{link}

The link works for one hour and only once. If you did not ask for this, ignore this mail; your password stays as it is.
{FOOTER}'''


def notice_text(name, what):
    return f'''Hello {name},

{what}

If that was you, there is nothing to do. If not, reset your password at https://opengtamap.org/forgot and write to us
(https://opengtamap.org/contact).
{FOOTER}'''
