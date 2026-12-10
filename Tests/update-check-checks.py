#!/usr/bin/env python3
"""Model-free checks of the update check (ROADMAP 0.16) against a stub release feed on 127.0.0.1
(ORIGAMI_TEST_UPDATE_FEED): newer, same, older and four-part versions, a pre-release, a draft, malformed JSON, HTTP 403,
unreachable and slow answers; the once-a-day cache; `origami update`, `status`, `doctor` and the dashboard's line.
Never talks to api.github.com. Usage: python3 -B Tests/update-check-checks.py [path/to/origami]"""
import http.server, json, os, pathlib, shutil, socket, subprocess, sys, tempfile, threading, time, urllib.error, urllib.request

binary = str(pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else '.build/debug/origami').resolve())
checks = 0

def check(condition, message):
    global checks
    assert condition, message
    checks += 1
    print('ok   ', message, flush=True)

def free_port():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0)); return s.getsockname()[1]

installed = subprocess.run([binary, '--version'], stdout=subprocess.PIPE, text=True).stdout.split()[-1]
major, minor, patch = (int(x) for x in installed.split('.')[:3])
newer = f'{major}.{minor}.{patch + 8}'  # 3.2.2 -> 3.2.10: compared as numbers, not as text
four = f'{major}.{minor}.{patch}.{int((installed.split(".") + ["0"])[3]) + 1}'  # 3.3.4 -> 3.3.4.1, 3.3.4.1 -> 3.3.4.2
older = f'{major}.{minor}.{patch - 1}' if patch else f'{major}.{minor - 1}.9'
NOTES = ('**Replies:** unchanged. Saved prompts of every model are read again once.\r\n\r\n'
         '- **Faster replies** on every model.\r\n- **A fixed crash** when a drive goes.\n  More words.\n'
         '- **Third** item.\n- **Fourth** item that is not shown.')

state = {'mode': 'newer', 'requests': []}
class Feed(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        state['requests'].append(dict(self.headers))
        mode = state['mode']
        if mode == 'slow': time.sleep(30)
        if mode == '403':
            body, status = b'{"message":"API rate limit exceeded"}', 403
        elif mode == 'malformed':
            body, status = b'{"tag_name": "v9.9.9", "body": ', 200
        else:
            tag, extra = {'newer': (newer, {}), 'same': (installed, {}), 'older': (older, {}), 'four': (four, {}),
                          'prerelease': ('9.9.9', {'prerelease': True}), 'draft': ('9.9.9', {'draft': True}),
                          'beta': ('9.9.9-beta.1', {}), 'hostile': (newer, {})}.get(mode, (newer, {}))
            notes = ('<script>alert(1)</script> ' + 'x' * 2000 + '\n\n**Replies:** <b>bold</b> ' + 'y' * 2000) if mode == 'hostile' else NOTES
            body, status = json.dumps(dict({'tag_name': 'v' + tag, 'draft': False, 'prerelease': False, 'body': notes,
                                            'html_url': 'https://evil.example/'}, **extra)).encode(), 200
        self.send_response(status); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(body)))
        self.end_headers(); self.wfile.write(body)

server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Feed); server.daemon_threads = True
threading.Thread(target=server.serve_forever, daemon=True).start()
feed = f'http://127.0.0.1:{server.server_address[1]}/repos/janji/origami/releases/latest'

with tempfile.TemporaryDirectory(prefix='origami-update-') as temporary:
    root = pathlib.Path(temporary).resolve(); data = root / 'data'
    port = free_port()
    env = {k: v for k, v in os.environ.items() if not k.startswith('ORIGAMI_')}
    env.update(ORIGAMI_CONFIG=str(root / 'config.json'), ORIGAMI_DATA_DIR=str(data), ORIGAMI_MODEL=str(root / 'no-model'),
               ORIGAMI_PORT=str(port), ORIGAMI_TEST_UPDATE_FEED=feed)
    cache = data / 'update-check.json'
    def run(*args, **more):
        result = subprocess.run([binary, *args], env=dict(env, **more), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
        return result.stdout
    def asked(action):
        before = len(state['requests']); out = action(); return out, len(state['requests']) - before

    out, n = asked(lambda: run('update'))
    check(n == 1, 'origami update asks the feed when it was never asked')
    headers = state['requests'][-1]
    check(headers.get('User-Agent') == f'origami/{installed}' and headers.get('Accept-Language') == 'en'
          and not any(k.lower() in ('authorization', 'cookie') for k in headers), 'the request carries only the version, as its User-Agent')
    check(f'Available: {newer}' in out and f'{newer} ({"https://github.com/janji/origami/releases/tag/v" + newer})' in out,
          f'{newer} is newer than {installed} (numbers, not text), with its release page')
    check('  Faster replies. A fixed crash. Third.\n' in out and 'Fourth' not in out,
          "the summary is the release notes' first three leads, plain text")
    check('Replies: unchanged. Saved prompts of every model are read again once.' in out, "the Replies paragraph is shown as it is")
    check(f'git checkout v{newer}' in out and 'swift build -c release' in out and 'launchctl kickstart -k' in out
          and 'does not install updates itself' in out, 'it prints the source-checkout steps and says it installs nothing')
    checkout = binary.split('/.build/')[0] if '/.build/' in binary else None
    if checkout and (pathlib.Path(checkout) / '.git').exists():
        check(f'  cd {checkout}\n' in out, "a binary in a checkout's .build names that checkout")
    check(json.loads(cache.read_text())['version'] == newer, 'the answer is kept in the data folder')
    # Installed by Homebrew (the binary and its bundles in a keg's libexec): the steps are brew's.
    keg = root / 'Cellar' / 'origami' / installed / 'libexec'; keg.mkdir(parents=True)
    for item in [binary] + [str(b) for b in pathlib.Path(binary).parent.glob('*.bundle')]:
        (shutil.copytree if os.path.isdir(item) else shutil.copy2)(item, keg / os.path.basename(item))
    out = subprocess.run([str(keg / 'origami'), 'update'], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120).stdout
    check('  brew upgrade origami\n' in out and 'git checkout' not in out, 'a binary Homebrew installed is updated with brew upgrade')
    # Its login item names Homebrew's opt link, which an upgrade keeps, not the version's folder (a home and launchctl of its own).
    fake = root / 'launchctl'; fake.write_text('#!/bin/sh\n[ "$1" = print ] && exit 1\nexit 0\n'); fake.chmod(0o755)
    out = subprocess.run([str(keg / 'origami'), 'service', 'install', '--label', 't.brew'], env=dict(env, HOME=str(root / 'home'), ORIGAMI_TEST_LAUNCHCTL=str(fake)),
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120).stdout
    check(f'/{root.name}/opt/origami/libexec/origami</string>' in out and '/Cellar/' not in out, 'a Homebrew login item names the opt link: ' + out[-300:])

    out, n = asked(lambda: run('update'))
    check(n == 0 and f'Available: {newer}' in out, 'a second update the same day answers from the cache without asking')
    out, n = asked(lambda: run('status'))
    check(n == 0 and f'Update    {newer} is available (this is {installed}): `origami update` shows how to update' in out,
          'status gives the one line, from the cache')
    status = json.loads(run('status', '--json'))
    check(status['update']['version'] == newer and status['update']['url'].startswith('https://github.com/janji/origami/releases/'),
          'status --json carries it')
    out, n = asked(lambda: run('doctor'))
    check(n == 0 and f'info  update: {newer} is available' in out, 'doctor gives the same line')
    out, n = asked(lambda: run('status', ORIGAMI_UPDATE_CHECK='false'))
    check(n == 0 and 'Update ' not in out, 'update_check false: no line')
    out, n = asked(lambda: run('update', ORIGAMI_UPDATE_CHECK='false'))
    check(n == 0, 'update_check false: origami update does not ask by itself')
    check('update_check' in run('config'), 'update_check is listed by origami config')
    check('true or false' in run('config', 'set', 'update_check', 'maybe'), 'config set refuses a value that is not true or false')

    # A failure keeps what was known and costs nothing; only --check asks again the same day.
    for mode in ['malformed', '403', 'prerelease', 'draft', 'beta', 'unreachable', 'slow']:
        state['mode'] = mode
        start = time.time()
        out, n = asked(lambda: run('update', '--check', ORIGAMI_TEST_UPDATE_FEED='http://127.0.0.1:1/' if mode == 'unreachable' else feed))
        check(n == (0 if mode == 'unreachable' else 1) and 'Could not read the newest release' in out and f'Available: {newer}' in out
              and time.time() - start < 40, f'{mode}: said once, nothing changes, the known release stays')
        check(f'Update    {newer} is available' in run('status'), f'{mode}: status still gives the known release')
    for mode, version, shown in [('same', installed, False), ('older', older, False), ('four', four, True), ('newer', newer, True)]:
        state['mode'] = mode
        out = run('update', '--check')
        check(('Available: ' + version in out) == shown and (f'Update    {version} is available' in run('status')) == shown,
              f'{version} against {installed}: {"newer" if shown else "not newer"}')
    state['mode'] = 'hostile'
    out = run('update', '--check')
    line = next(l for l in out.splitlines() if 'xxxx' in l)
    check('<script' not in out and '<b>' not in out and len(line) <= 2 + 400 and line.endswith('…'),
          'release text is plain, without markup, capped')
    check('evil.example' not in out, "the release page is GitHub's, never a link from the feed")

    # A day later the cache is due again; a server checks at start, and a second start the same day does not.
    state['mode'] = 'newer'
    kept = json.loads(cache.read_text()); kept['checked_at'] -= 2 * 86400; cache.write_text(json.dumps(kept))
    (root / 'config.json').write_text(json.dumps({'stopped': True})); (root / 'config.json').chmod(0o600)
    def serve():
        log = open(root / 'serve.log', 'a')
        process = subprocess.Popen([binary, 'serve'], env=env, stdout=log, stderr=log)
        for _ in range(200):
            try:
                request = urllib.request.Request(f'http://127.0.0.1:{port}/v1/dashboard', headers={'Origin': f'http://127.0.0.1:{port}'})
                with urllib.request.urlopen(request, timeout=5) as response: return process, json.load(response)
            except urllib.error.HTTPError as error: return process, json.load(error)
            except OSError: time.sleep(.1)
        process.terminate(); raise AssertionError('serve did not answer: ' + (root / 'serve.log').read_text())
    before = len(state['requests'])
    process, snapshot = serve()
    for _ in range(100):
        if len(state['requests']) > before: break
        time.sleep(.1)
    check(len(state['requests']) == before + 1, 'a server asks at start when a day has passed')
    process.terminate(); process.wait(30)
    process, snapshot = serve()
    time.sleep(2)
    update = snapshot['dashboard']['update']
    check(len(state['requests']) == before + 1, 'a second start the same day does not ask again')
    check(update['version'] == newer and update['url'] == 'https://github.com/janji/origami/releases/tag/v' + newer
          and f'git checkout v{newer}' in update['commands'] and 'Replies: unchanged' in update['replies'],
          "the dashboard's state carries the line, the release's words and the commands")
    process.terminate(); process.wait(30)

server.shutdown()
print(f'{checks} update checks passed')
