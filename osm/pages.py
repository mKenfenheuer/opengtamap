"""The website around the editor: pages rendered on the server.

Every value that comes from a user or the database goes through esc().
Forms carry a CSRF token that server.py checks.
"""
import html, json, os, time, urllib.parse

import osmdb

BRAND = 'OpenGTAMap'
esc = lambda s: html.escape(str(s if s is not None else ''), quote=True)
KIND_LABEL = {'node': 'Node', 'way': 'Way', 'relation': 'Relation'}


def ago(ts):
    try:
        t = time.mktime(time.strptime(ts, '%Y-%m-%dT%H:%M:%SZ')) - time.timezone
    except (TypeError, ValueError):
        return esc(ts)
    s = max(0, time.time() - t)
    for unit, n in (('year', 31536000), ('month', 2592000), ('day', 86400), ('hour', 3600), ('minute', 60)):
        if s >= n:
            k = int(s // n); text = f'{k} {unit}{"s" if k != 1 else ""} ago'; break
    else:
        text = 'just now'
    return f'<time datetime="{esc(ts)}" title="{esc(ts)}">{text}</time>'


def user_link(name):
    return f'<a href="/user/{urllib.parse.quote(name)}">{esc(name)}</a>'


def layout(title, body, user=None, csrf='', head='', page_class=''):
    if user:
        right = (f'<a class="who" href="/user/{urllib.parse.quote(user["display_name"])}">{esc(user["display_name"])}</a>'
                 f'<a href="/account">Settings</a>'
                 f'<form method="post" action="/logout" class="inline"><input type="hidden" name="csrf" value="{esc(csrf)}">'
                 f'<button type="submit" class="link">Log out</button></form>')
    else:
        right = '<a href="/login">Log in</a><a class="button" href="/signup">Sign up</a>'
    return f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)} · {BRAND}</title>
<link rel="icon" href="/favicon.svg" type="image/svg+xml">
<link rel="icon" href="/favicon.ico" sizes="48x48">
<link rel="apple-touch-icon" href="/apple-touch-icon.png">
<link rel="stylesheet" href="/site.css">
{head}
</head>
<body class="{page_class}">
<header class="top">
  <a class="brand" href="/">{BRAND}</a>
  <nav class="main"><a href="/edit" id="nav-edit">Edit</a><a href="/history">History</a><a href="/db/">Data</a><a href="/contact">Contact</a><a href="/copyright">Copyright</a><a href="/imprint" id="nav-imprint">Imprint</a><a href="/privacy" id="nav-privacy">Privacy</a></nav>
  <nav class="user">{right}</nav>
</header>
{body}
</body>
</html>'''


LEAFLET_HEAD = '<link rel="stylesheet" href="/maplibre/maplibre-gl.css"><script src="/maplibre/maplibre-gl.js"></script><script src="/site.js"></script>'


def progress_card(pr):
    """What is left to check of the map the models drew, per kind."""
    if not pr or not pr['total']: return ''
    pct = lambda c, t: 100.0 * c / t if t else 100.0
    rows = ''.join(
        f'<li><span class="label">{esc(k["label"])}</span><span class="bar"><i style="width:{pct(k["checked"], k["total"]):.1f}%"></i></span>'
        f'<span class="num">{k["left"]:,} left</span></li>' for k in pr['kinds'] if k['total'])
    return f'''<section class="progress">
    <h2>Checking the map</h2>
    <p>The models drew {pr["total"]:,} roads, buildings and areas. Mappers have checked
    <b>{pr["checked"]:,}</b> ({pct(pr["checked"], pr["total"]):.1f}%); {pr["left"]:,} are left.</p>
    <div class="bar big"><i style="width:{pct(pr["checked"], pr["total"]):.1f}%"></i></div>
    <ul class="kinds">{rows}</ul>
    <p class="muted">Switch on <i>Unchecked</i> on the map to see them. In the editor, <i>Next unchecked</i>
    (Shift+J) goes to the nearest one, <i>Least sure</i> (Shift+L) to the one nearby the game's map agrees with
    least; fix it if needed, then <i>Checked</i> (Shift+K) and save. <i>Confirm sure ones</i> checks everything
    in view the game's map confirms, in one step.</p>
  </section>'''


def home(user, csrf, recent, progress=None):
    items = ''.join(changeset_item(c) for c in recent) or '<p class="muted">No edits yet.</p>'
    body = f'''
<main class="home">
  <section class="map-pane"><div id="map" class="map" data-view="15/-0.00135/-0.00572"></div>
    <a class="button primary edit-here" id="edit-here" href="/edit">Edit this area</a></section>
  <aside class="side">
    <h1>{BRAND}</h1>
    <p>A free, editable map of Leonida, made by its players. Everyone can add roads, buildings,
    places and points of interest; every change is kept, with its author.</p>
    <p>{'<a class="button primary" href="/edit">Start editing</a>' if user else '<a class="button primary" href="/signup">Sign up to edit</a> <a class="button" href="/login">Log in</a>'}</p>
    {progress_card(progress)}
    <section class="community">
      <h2>Join the community</h2>
      <p>Talk with other mappers on our Discord server: what to map next, how to tag something, what you found
      in the trailers and screenshots.</p>
      <p><a class="button discord" href="{DISCORD}" target="_blank" rel="noopener">Join the Discord server</a></p>
      <p class="muted">The code is on <a href="{GITHUB_CODE}">GitHub</a>, the whole database too
      (<a href="/db/">download</a>, <a href="{GITHUB_DB}">GitHub</a>).</p>
    </section>
    <h2>Recent changes</h2>
    <ul class="changesets">{items}</ul>
    <p><a href="/history">All changes</a></p>
  </aside>
</main>'''
    return layout('Home', body, user, csrf, LEAFLET_HEAD, 'page-home')


def changeset_item(c):
    comment = c['tags'].get('comment') or '(no comment)'
    return (f'<li><a class="comment" href="/changeset/{c["id"]}">{esc(comment)}</a>'
            f'<span class="meta">{user_link(c["user"])} · {ago(c.get("closed_at") or c["created_at"])} · '
            f'{c["changes_count"]} change{"s" if c["changes_count"] != 1 else ""} · #{c["id"]}</span></li>')


def form_page(title, inner, user=None, csrf=''):
    return layout(title, f'<main class="narrow"><h1>{esc(title)}</h1>{inner}</main>', user, csrf)


def login_page(form_csrf, error='', name='', next_=''):
    err = f'<p class="error">{esc(error)}</p>' if error else ''
    return form_page('Log in', f'''{err}
<form method="post" action="/login" class="stack">
  <input type="hidden" name="csrf" value="{esc(form_csrf)}">
  <input type="hidden" name="next" id="next" value="{esc(next_)}">
  <label>Display name or email<input name="name" value="{esc(name)}" autocomplete="username" required autofocus></label>
  <label>Password<input type="password" name="password" autocomplete="current-password" required></label>
  <button type="submit" class="button primary">Log in</button>
</form>
<p><a href="/forgot">Forgot your password?</a> · New here? <a href="/signup">Create an account</a>.</p>
<script>/* keep the map position the editor was opened at */
var n = document.getElementById('next'); if (n.value && location.hash && n.value.indexOf('#') < 0) n.value += location.hash;</script>''')


def signup_page(form_csrf, error='', values=None):
    v = values or {}
    err = f'<p class="error">{esc(error)}</p>' if error else ''
    return form_page('Sign up', f'''{err}
<form method="post" action="/signup" class="stack">
  <input type="hidden" name="csrf" value="{esc(form_csrf)}">
  <label>Display name<input name="name" value="{esc(v.get('name', ''))}" autocomplete="username" minlength="3" maxlength="40" required autofocus>
    <small>Shown with every change you make.</small></label>
  <label>Email<input type="email" name="email" value="{esc(v.get('email', ''))}" autocomplete="email" required>
    <small>Never shown to anyone. We send you a link to confirm it before you can edit.</small></label>
  <label>Password<input type="password" name="password" autocomplete="new-password" minlength="8" required></label>
  <label>Password again<input type="password" name="password2" autocomplete="new-password" minlength="8" required></label>
  <label class="check"><input type="checkbox" name="terms" value="1" required> I agree that what I add to the map is published under the
    Open Database License (see the <a href="/copyright" target="_blank">copyright page</a>), and that my edits are
    published with my display name (see the <a href="/privacy" target="_blank">privacy policy</a>).</label>
  <button type="submit" class="button primary">Create account</button>
</form>
<p>Already have an account? <a href="/login">Log in</a>.</p>''')


def reset_page(form_csrf, who, error=''):
    err = f'<p class="error">{esc(error)}</p>' if error else ''
    return form_page('Set your password', f'''{err}
<p>Account: <b>{esc(who['display_name'])}</b></p>
<form method="post" class="stack">
  <input type="hidden" name="csrf" value="{esc(form_csrf)}">
  <label>New password<input type="password" name="password" autocomplete="new-password" minlength="8" required autofocus></label>
  <label>New password again<input type="password" name="password2" autocomplete="new-password" minlength="8" required></label>
  <label>Email<input type="email" name="email" value="{esc(who.get('email') or '')}" autocomplete="email">
    <small>Never shown to anyone. A new address counts once you open the link we mail to it.</small></label>
  <button type="submit" class="button primary">Save and log in</button>
</form>''')


def account_page(user, csrf, message='', error='', pending=None):
    msg = (f'<p class="ok">{esc(message)}</p>' if message else '') + (f'<p class="error">{esc(error)}</p>' if error else '')
    if not user['email']: state = 'No address yet.'
    elif user['email_verified']: state = 'Confirmed.'
    else: state = 'Not confirmed yet: <a href="/confirm">send the link again</a>.'
    if pending and pending.lower() != (user['email'] or '').lower():
        state += f' Waiting for you to open the link we sent to {esc(pending)}.'
    return form_page('Settings', f'''{msg}
<form method="post" action="/account" class="stack">
  <input type="hidden" name="csrf" value="{esc(csrf)}">
  <label>About you<textarea name="description" rows="5" maxlength="2000">{esc(user['description'])}</textarea>
    <small>Shown on your profile page.</small></label>
  <h2>E-mail address</h2>
  <label>E-mail<input type="email" name="email" value="{esc(user['email'] or '')}" autocomplete="email">
    <small>{state} Never shown to anyone. A new address counts once you open the link we mail to it.</small></label>
  <h2>Change password</h2>
  <label>New password<input type="password" name="new" autocomplete="new-password" minlength="8"></label>
  <label>Current password<input type="password" name="old" autocomplete="current-password">
    <small>Needed to change the e-mail address or the password.</small></label>
  <button type="submit" class="button primary">Save</button>
</form>''', user, csrf)


def forgot_page(form_csrf, error='', sent=False):
    if sent:
        return form_page('Check your inbox', '''<p>If an account with that name or address exists, we have sent a link to its
e-mail address. It works for one hour. Look in your spam folder too.</p>
<p><a href="/login">Back to log in</a></p>''')
    err = f'<p class="error">{esc(error)}</p>' if error else ''
    return form_page('Forgot your password?', f'''{err}
<p>Enter your display name or e-mail address. We mail you a link to choose a new password.</p>
<form method="post" action="/forgot" class="stack">
  <input type="hidden" name="csrf" value="{esc(form_csrf)}">
  <label>Display name or email<input name="name" autocomplete="username" required autofocus></label>
  <button type="submit" class="button primary">Send the link</button>
</form>''')


def confirm_page(user, csrf, pending=None, message='', error=''):
    msg = (f'<p class="ok">{esc(message)}</p>' if message else '') + (f'<p class="error">{esc(error)}</p>' if error else '')
    to = pending or (None if user['email_verified'] else user['email'])
    if not to:
        return form_page('E-mail confirmed', f'''{msg}<p>Your address {esc(user['email'])} is confirmed.</p>
<p><a class="button primary" href="/edit">Start editing</a></p>''', user, csrf)
    later = '' if user['email_verified'] else ' Until then you can look around, but not edit.'
    return form_page('Confirm your e-mail address', f'''{msg}
<p>We have sent a link to <b>{esc(to)}</b>. Open it to confirm the address; it works for 48 hours.{later}</p>
<p>Nothing arrived after a few minutes? Look in your spam folder, then send it again. A wrong address can be
corrected in the <a href="/account">settings</a>.</p>
<form method="post" action="/confirm" class="stack">
  <input type="hidden" name="csrf" value="{esc(csrf)}">
  <button type="submit" class="button">Send the link again</button>
</form>''', user, csrf)


def verified_page(user, csrf, who):
    if user and user['id'] == who['id']: user = who
    nxt = ('<a class="button primary" href="/edit">Start editing</a>' if user
           else '<a class="button primary" href="/login?next=/edit">Log in and edit</a>')
    return form_page('E-mail confirmed', f'''<p>Thank you, {esc(who['display_name'])}. {esc(who['email'])} is now the address of
your account.</p><p>{nxt}</p>''', user, csrf)


def history_page(user, csrf, items, older):
    lis = ''.join(changeset_item(c) for c in items) or '<p class="muted">No changes.</p>'
    more = f'<p><a class="button" href="/history?before={older}">Older changes</a></p>' if older else ''
    return layout('History', f'<main class="narrow wide"><h1>Recent changes</h1><ul class="changesets">{lis}</ul>{more}</main>', user, csrf)


def changeset_page(user, csrf, c, contents, page, per_page):
    tags = ''.join(f'<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>' for k, v in c['tags'].items() if k != 'comment')
    rows = ''.join(f'<li class="act-{a}"><span class="act">{a}</span> <a href="/{k}/{i}">{KIND_LABEL[k]} {i}</a> '
                   f'<span class="muted">v{v}</span></li>' for k, i, v, a in contents)
    nav = ''
    if page > 0: nav += f'<a class="button" href="?page={page - 1}">Previous</a> '
    if len(contents) == per_page: nav += f'<a class="button" href="?page={page + 1}">Next</a>'
    bbox = json.dumps([c.get('minlat'), c.get('minlon'), c.get('maxlat'), c.get('maxlon')]) if 'minlat' in c else 'null'
    status = f'Closed {ago(c["closed_at"])}' if c.get('closed_at') else 'Open'
    body = f'''
<main class="split">
  <section class="detail">
    <p class="crumb"><a href="/history">History</a> › Changeset #{c["id"]}</p>
    <h1>{esc(c['tags'].get('comment') or '(no comment)')}</h1>
    <p class="meta">By {user_link(c['user'])} · created {ago(c['created_at'])} · {status} · {c['changes_count']} changes</p>
    {f'<table class="tags">{tags}</table>' if tags else ''}
    <h2>Changed elements</h2>
    <ul class="elements">{rows or '<li class="muted">Nothing.</li>'}</ul>
    <p>{nav}</p>
  </section>
  <section class="map-pane"><div id="map" class="map" data-bbox='{bbox}'></div></section>
</main>'''
    return layout(f'Changeset #{c["id"]}', body, user, csrf, LEAFLET_HEAD, 'page-detail')


def tag_table(tags, prev=None):
    if not tags: return '<p class="muted">No tags.</p>'
    out = []
    for k in sorted(tags):
        cls = ''
        if prev is not None:
            cls = ' class="added"' if k not in prev else (' class="changed"' if prev[k] != tags[k] else '')
        out.append(f'<tr{cls}><th>{esc(k)}</th><td>{esc(tags[k])}</td></tr>')
    removed = ''.join(f'<tr class="removed"><th>{esc(k)}</th><td>{esc(prev[k])}</td></tr>' for k in sorted(prev or {}) if k not in tags)
    return f'<table class="tags">{"".join(out)}{removed}</table>'


def element_page(user, csrf, kind, i, versions, parents, geom):
    cur = versions[-1]
    tags = cur.get('tags', {})
    name = tags.get('name')
    title = f'{KIND_LABEL[kind]}: {name} ({i})' if name else f'{KIND_LABEL[kind]} {i}'
    deleted = cur.get('visible') is False
    hist = []
    for idx, v in enumerate(versions):
        before = versions[idx - 1].get('tags', {}) if idx else None
        state = 'deleted' if v.get('visible') is False else ''
        hist.append(f'''<li class="{state}"><div class="vhead"><b>Version #{v["version"]}</b> · {user_link(v["user"])} ·
          {ago(v["timestamp"])} · <a href="/changeset/{v["changeset"]}">changeset #{v["changeset"]}</a>{' · deleted' if state else ''}</div>
          {'' if state else tag_table(v.get('tags', {}), before)}</li>''')
    hist = ''.join(reversed(hist))
    parts = ''
    if kind == 'way' and not deleted:
        parts = f'<p class="muted">{len(cur.get("nodes", []))} nodes</p>'
    if kind == 'relation' and not deleted:
        parts = '<ul class="elements">' + ''.join(
            f'<li><a href="/{m["type"]}/{m["ref"]}">{KIND_LABEL[m["type"]]} {m["ref"]}</a> <span class="muted">{esc(m["role"])}</span></li>'
            for m in cur.get('members', [])[:500]) + '</ul>'
    par = ''.join(f'<li><a href="/{k}/{p}">{KIND_LABEL[k]} {p}</a></li>' for k, p in parents[:200])
    edit = '' if deleted else f'<a class="button primary" href="/edit#id={kind[0]}{i}">Edit in the editor</a>'
    body = f'''
<main class="split">
  <section class="detail">
    <h1>{esc(title)}</h1>
    <p>{edit}</p>
    {'<p class="error">This element has been deleted.</p>' if deleted else ''}
    <h2>Tags</h2>{'' if deleted else tag_table(tags)}
    {f'<h2>Members</h2>{parts}' if kind == 'relation' else parts}
    {f'<h2>Part of</h2><ul class="elements">{par}</ul>' if par else ''}
    <h2 id="history">History</h2>
    <ol class="versions">{hist}</ol>
  </section>
  <section class="map-pane"><div id="map" class="map" data-geom='{esc(json.dumps(geom)) if geom else "null"}'></div></section>
</main>'''
    return layout(title, body, user, csrf, LEAFLET_HEAD, 'page-detail')


def user_page(viewer, csrf, u, changesets, older, stats):
    items = ''.join(changeset_item(c) for c in changesets) or '<p class="muted">No edits yet.</p>'
    more = f'<p><a class="button" href="?before={older}">Older changes</a></p>' if older else ''
    admin = ''
    if viewer and viewer['role'] == 'admin' and viewer['id'] != u['id'] and u['role'] != 'system':
        action = 'unsuspend' if u['status'] == 'suspended' else 'suspend'
        admin = (f'<form method="post" action="/user/{urllib.parse.quote(u["display_name"])}/{action}" class="inline">'
                 f'<input type="hidden" name="csrf" value="{esc(csrf)}"><button class="button" type="submit">'
                 f'{"Lift suspension" if action == "unsuspend" else "Suspend this account"}</button></form>')
    role = {'admin': 'Administrator', 'system': 'System account', 'moderator': 'Moderator'}.get(u['role'], '')
    body = f'''
<main class="narrow wide">
  <h1>{esc(u['display_name'])}</h1>
  <p class="meta">Mapper since {ago(u['created'])}{' · ' + role if role else ''}{' · <b>suspended</b>' if u['status'] == 'suspended' else ''}
    · {stats['changesets']} changesets · {stats['changes']} changes</p>
  {f'<p class="about">{esc(u["description"])}</p>' if u['description'] else ''}
  {admin}
  <h2>Changes</h2>
  <ul class="changesets">{items}</ul>{more}
</main>'''
    return layout(u['display_name'], body, viewer, csrf)


EXPORT_DIR = None


DISCORD = 'https://discord.gg/YQjquYuUHB'
GITHUB_CODE = 'https://github.com/mKenfenheuer/opengtamap'
GITHUB_DB = 'https://github.com/mKenfenheuer/opengtamap-db'
CONTACT = {'name': 'Maximilian Kenfenheuer', 'street': 'Lindenweg 6', 'city': '42929 Wermelskirchen', 'country': 'Germany',
           'phone': '+49 1525 9431 186', 'email': 'maximilian@mkenfenheuer.de', 'web': 'https://www.mkenfenheuer.de/'}


def downloads():
    """Links to the nightly database export (osm/db_export.py), with size and date."""
    import time
    items = []
    for name, what in (('leonida.osm.gz', 'the whole map as OpenStreetMap XML, for osmium, tilemaker, JOSM and the like'),
                       ('leonida.geojson.gz', 'every tagged feature as GeoJSON, multipolygons assembled')):
        f = os.path.join(EXPORT_DIR or '', 'latest', name)
        if not EXPORT_DIR or not os.path.isfile(f): continue
        st = os.stat(f)
        items.append(f'<li><a href="/db/latest/{name}">{name}</a> ({st.st_size / 1e6:.0f} MB, '
                     f'{time.strftime("%Y-%m-%d", time.gmtime(st.st_mtime))}): {what}</li>')
    if not items: return '<p>The nightly export is not ready yet.</p>'
    return ('<p>The whole database, exported every night: the map as it is now and every changeset as osmChange, '
            'to stay in sync. Browse it at <a href="/db/">/db/</a> (with <a href="/db/index.json">index.json</a> for scripts), '
            f'or clone it from <a href="{GITHUB_DB}">GitHub</a>. Coordinates are in degrees as in the editor; elements the '
            'models drew and no mapper has checked yet carry <code>ogm:review=model</code>.</p><ul>' + ''.join(items) +
            '<li><a href="/db/changesets/">changesets/</a>: every changeset as osmChange, with its metadata</li></ul>')


def contact_page(user, csrf):
    c = CONTACT
    return form_page('Contact', f'''
<p>Questions, ideas or something wrong on the map? The quickest way is the community:</p>
<ul>
<li><b>Discord:</b> <a href="{DISCORD}" target="_blank" rel="noopener">join the OpenGTAMap server</a>, for questions about
mapping and tagging and to talk with other mappers.</li>
<li><b>Bugs and features of the site:</b> <a href="{GITHUB_CODE}/issues">GitHub issues</a>.</li>
<li><b>Mistakes on the map:</b> fix them yourself in the <a href="/edit">editor</a>, every account can edit.</li>
</ul>
<p>For everything else, and for legal matters, write to <a href="mailto:{c['email']}">{c['email']}</a>.
The operator's full details are in the <a href="/imprint">imprint</a>, how the site handles your data in the
<a href="/privacy">privacy policy</a>.</p>''', user, csrf)


def imprint_page(user, csrf):
    c = CONTACT
    addr = f"{c['name']}<br>{c['street']}<br>{c['city']}<br>{c['country']}"
    return form_page('Imprint', f'''
<p class="muted">Impressum. Information pursuant to § 5 DDG (Digitale-Dienste-Gesetz, Germany).</p>
<h2>Operator</h2>
<p>{addr}</p>
<p>Phone: {c['phone']}<br>Email: <a href="mailto:{c['email']}">{c['email']}</a><br>
Web: <a href="{c['web']}">{c['web'].replace('https://', '').rstrip('/')}</a></p>
<h2>Responsible for the content</h2>
<p>Pursuant to § 18 (2) MStV: {addr}</p>
<p>The map data is written by the community of mappers; each change shows its author in the
<a href="/history">history</a>.</p>
<h2>Liability for content</h2>
<p>The pages of this site were made with care, but no guarantee is given that the content is accurate, complete or
current. As a service provider the operator is responsible for his own content under the general laws (§ 7 (1) DDG);
under §§ 8 to 10 DDG he is not obliged to monitor information that users transmit or store, such as their edits to
the map. Obligations to remove or block information under the general laws remain unaffected. Once a
specific infringement becomes known, the content in question is removed at once.</p>
<h2>Liability for links</h2>
<p>This site links to websites of third parties, whose content the operator has no influence on; their providers are
responsible for it. No infringement was evident when the links were set. Should one become known, the link is removed
at once.</p>
<h2>Copyright</h2>
<p>The map data is published under the Open Database License, the code under the GNU General Public License,
version 2 (see <a href="/copyright">copyright and licence</a>). Grand Theft Auto and Leonida are trademarks of
Take-Two Interactive and Rockstar Games; {BRAND} is a fan project and is not affiliated with them.</p>
<h2>Consumer dispute resolution</h2>
<p>The operator is neither willing nor obliged to take part in dispute resolution proceedings before a consumer
arbitration board.</p>''', user, csrf)


def privacy_page(user, csrf):
    c = CONTACT
    return form_page('Privacy policy', f'''
<p class="muted">Datenschutzerklärung. As of December 2026.</p>
<p>{BRAND} collects as little as it can: no analytics, no advertising, no tracking, and nothing is sold or passed on
beyond what this page describes.</p>

<h2>Who is responsible</h2>
<p>The controller under the GDPR is {c['name']}, {c['street']}, {c['city']}, {c['country']},
<a href="mailto:{c['email']}">{c['email']}</a> (see the <a href="/imprint">imprint</a>).</p>

<h2>Visiting the site</h2>
<p>The site runs on the operator's own servers. Requests reach them through Cloudflare (Cloudflare, Inc., USA), which
protects the site against attacks and delivers it quickly. Cloudflare processes your IP address and the details of each
request (page, time, browser) for this, as a processor on the operator's behalf; it is certified under the EU-US Data
Privacy Framework. The operator's reverse proxy logs each request: the address it came from (behind Cloudflare usually a
Cloudflare address), time, page, status, size and browser identification. These logs are kept for 14 days and used only to
keep the site running and safe. Legal basis: legitimate interest in a secure, working site (Art. 6 (1) (f) GDPR).</p>
<p>The map, its fonts and its background, and the editor with everything it needs, are served by this site itself;
using them sends no request to anyone else.</p>

<h2>Cookies and storage in your browser</h2>
<ul>
<li><code>ogm_session</code>: keeps you logged in, for 30 days or until you log out.</li>
<li><code>ogm_form</code>: protects the forms against cross-site requests; deleted when you close the browser.</li>
<li>Local storage: where you last looked at the map and which switches (3D, Unchecked) you turned on, and in the editor
its own settings and your login for this browser. This stays on your device.</li>
</ul>
<p>All of this is needed for what you asked the site to do, so no consent is needed (§ 25 (2) no. 2 TDDDG).</p>

<h2>Your account</h2>
<p>To edit you create an account with a display name, an e-mail address and a password. The password is stored only as a
salted hash (PBKDF2). The e-mail address is never shown to anyone. It is used to log in, to answer you, and for the mails the
account needs: the link that confirms the address (you can edit once it is confirmed), links to reset a forgotten password,
and a notice when the password or the address changes. There are no newsletters or other mails. These mails are sent from
noreply@opengtamap.org through the operator's own mail server; on the way they pass the mail server that hosts your
address. If you reply to one, your reply reaches the operator and is handled like any other message (see Contact
below). You may add a text about yourself to your profile. Legal
basis: the contract of using the site (Art. 6 (1) (b) GDPR).</p>

<h2>Your edits are public</h2>
<p>Like OpenStreetMap, {BRAND} is an open database. Every change you save is published with your display name, its time and
your comment, in the <a href="/history">history</a>, on your profile page and in the
<a href="/db/">nightly database export</a> (also on GitHub, run by GitHub, Inc., USA, certified under the EU-US Data
Privacy Framework), under the Open Database License. Each saved changeset is also posted, with your display name, comment,
number of changes and a link, to the channel #map-changes of the {BRAND} Discord server (Discord Inc., USA). Your profile text is public too. Do not put personal details in your
display name, comments or profile that you do not want to be public. Legal basis: Art. 6 (1) (b) GDPR; the history is kept
because the licence requires that every change can be traced to its author.</p>

<h2>The editor</h2>
<p>The editor, iD, is the one OpenStreetMap uses, set up so that it talks only to this site: its tag presets, fields and
background are served from here, and the services it uses on openstreetmap.org that look at the real world (place search,
tag suggestions, brand names, street-level photos, Wikidata and Wikipedia) are switched off. Links in its help panel lead to
other sites only when you click them.</p>

<h2>Contact</h2>
<p>If you write by e-mail, your message and address are used only to answer you and deleted when the matter is closed,
unless the law requires keeping them. The Discord server is a link to Discord (Discord Inc., USA); what you do there is
covered by Discord's own privacy policy.</p>

<h2>How long data is kept</h2>
<p>Account data is kept as long as the account exists. Database backups are kept for 14 days, on the operator's own
servers. Server logs are kept for 14 days.</p>

<h2>Your rights</h2>
<p>You have the right to access your data (Art. 15 GDPR), to have it corrected (Art. 16) or erased (Art. 17), to restrict
its processing (Art. 18), to receive it in a portable format (Art. 20) and to object to processing based on legitimate
interest (Art. 21). Write to <a href="mailto:{c['email']}">{c['email']}</a>. If you ask for your account to be deleted,
your e-mail address, password and profile text are removed and your display name is replaced with a neutral one; your edits
stay in the map and its history under that name, as the licence requires. Backups still hold the old data for up to
14 days.</p>
<p>You may also complain to a data protection authority, for example the one responsible for the operator:
Landesbeauftragte für Datenschutz und Informationsfreiheit Nordrhein-Westfalen, Kavalleriestraße 2–4, 40213 Düsseldorf,
<a href="https://www.ldi.nrw.de">ldi.nrw.de</a>.</p>''', user, csrf)


def copyright_page(user, csrf):
    return form_page('Copyright and licence', f'''
<p>{BRAND} is an open, community-made map of Leonida.</p>
<h2>Map data</h2>
<p>The map data is available under the <a href="https://opendatacommons.org/licenses/odbl/1-0/">Open Database
License 1.0</a> (ODbL), as OpenStreetMap's is. You may copy, share and adapt it, as long as you credit
"© {BRAND} contributors" and share what you build on the database under the same licence.</p>
<p>By editing the map you agree that your contributions are published under these terms.</p>
<h2>Download</h2>
{downloads()}
<h2>Sources</h2>
<p>The map started as a vectorisation of the official GTA VI map as published by
<a href="https://map.gtadb.org">GTADB</a> under the Creative Commons Attribution 4.0 licence
("GTA VI Map Tiles (CC BY 4.0) — https://map.gtadb.org"), which is also the background in the editor.
Roads, buildings and land cover were then read off that map by OpenGTAMap's own models.</p>
<ul>
<li>Place names, districts and points of interest: GTADB's landmark list (CC BY 4.0, gtadb.org and all contributors).</li>
<li>Relief, contour lines and sea depth: GTADB's elevation grid of Leonida.</li>
<li>Wetlands, fields and industrial areas, and a model input for the relief: the Yanis GTA VI Community Map
(V18), as published on GTADB.</li>
</ul>
<p>Everything since was added by the people listed in the <a href="/history">history</a>.</p>
<h2>Software</h2>
<p>The site's code is free software under the GNU General Public License, version 2, and on
<a href="https://github.com/mKenfenheuer/opengtamap">GitHub</a>. The editor is
<a href="https://github.com/openstreetmap/iD">iD</a> (ISC licence), the editor of OpenStreetMap; the maps
on this site use <a href="https://leafletjs.com">Leaflet</a> (BSD 2-Clause).</p>
<p>Grand Theft Auto and Leonida are trademarks of Take-Two Interactive and Rockstar Games.
{BRAND} is a fan project and is not affiliated with them.</p>''', user, csrf)


def edit_page(user, csrf, token):
    """iD below the site header, already logged in as the user."""
    head = f'''<link rel="stylesheet" href="/id/iD.css"><link rel="stylesheet" href="/editor.css">
<script>window.OGM = {json.dumps({'token': token, 'user': user['display_name']})};</script>'''
    body = '''
<div id="id-container"></div>
<div id="lm-tools">
  <button id="lm-review" type="button" title="Highlight what the OpenGTAMap models drew that no mapper has checked yet">Unchecked</button>
  <button id="lm-next" type="button" title="Go to the nearest unchecked element (Shift+J)">Next unchecked</button>
  <button id="lm-doubt" type="button" title="Go to the unchecked element nearby the game map agrees with least (Shift+L)">Least sure</button>
  <button id="lm-sure" type="button" title="Mark everything in view the game map confirms (90 % or more) as checked, in one step you still save">Confirm sure ones</button>
  <button id="lm-checked" type="button" title="The selection is right: remove ogm:review from it (Shift+K)">Checked</button>
  <button id="lm-union" type="button" title="Merge the selected touching areas into one (Shift+U)">Union areas</button>
  <span id="lm-msg" role="status"></span>
</div>
<div id="lm-credit">Background: GTA VI Map Tiles (CC BY 4.0) — <a href="https://map.gtadb.org" target="_blank" rel="noopener">map.gtadb.org</a></div>
<script src="/aes.js"></script>
<script src="/subtle-shim.js"></script>
<script src="/polygon-clipping.js"></script>
<script src="/id/iD.min.js"></script>
<script src="/editor.js"></script>'''
    return layout('Edit', body, user, csrf, head, 'page-edit')


def error_page(user, csrf, code, message):
    return layout(str(code), f'<main class="narrow"><h1>{esc(message)}</h1><p><a href="/">Back to the map</a></p></main>', user, csrf)


def authorize_error(message):
    return error_page(None, '', 400, message)
