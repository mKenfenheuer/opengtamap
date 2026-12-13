"""Posts every changeset a mapper closes to the Discord server's #map-changes.

The webhook URL (a secret: whoever has it can post to the channel) is read
from OGM_DISCORD_WEBHOOK or from the file discord_webhook.url next to the
database (the operator puts it there). Without one nothing is posted.
Posting runs in a thread of its own and never holds up or breaks a save;
the message mentions no one, whatever the changeset comment says.
"""
import json, os, threading, urllib.request

SITE = 'https://opengtamap.org'
WEBHOOK_FILE = None                     # set by server.py: <database folder>/discord_webhook.url


def webhook_url():
    url = os.environ.get('OGM_DISCORD_WEBHOOK')
    if not url and WEBHOOK_FILE and os.path.isfile(WEBHOOK_FILE):
        url = open(WEBHOOK_FILE).read().strip()
    return url if url and url.startswith('https://discord.com/api/webhooks/') else None


def message(c):
    """The Discord message for a changeset (api.changeset_json)."""
    comment = (c['tags'].get('comment') or '(no comment)').strip()
    n = c['changes_count']
    embed = {'title': comment[:250], 'url': f'{SITE}/changeset/{c["id"]}', 'color': 0x7092FF,
             'author': {'name': c['user'], 'url': f'{SITE}/user/{urllib.request.quote(c["user"])}'},
             'description': f'{n:,} change{"s" if n != 1 else ""} · changeset #{c["id"]}',
             'timestamp': c.get('closed_at') or c['created_at'], 'footer': {'text': 'OpenGTAMap'}}
    if c.get('minlat') is not None:
        lat, lon = (c['minlat'] + c['maxlat']) / 2, (c['minlon'] + c['maxlon']) / 2
        embed['description'] += f' · [on the map]({SITE}/#map=17/{lat:.5f}/{lon:.5f})'
    return {'username': 'OpenGTAMap', 'embeds': [embed], 'allowed_mentions': {'parse': []}}


def post_changeset(c):
    url = webhook_url()
    if not url: return

    def send():
        try:
            req = urllib.request.Request(url, data=json.dumps(message(c)).encode(), method='POST',
                                         headers={'Content-Type': 'application/json', 'User-Agent': 'OpenGTAMap (https://opengtamap.org)'})
            urllib.request.urlopen(req, timeout=10).read()
        except Exception as e:                           # Discord down or the webhook deleted: the save is done anyway
            print(f'discord: changeset {c["id"]} not posted: {e}', flush=True)
    threading.Thread(target=send, daemon=True).start()
