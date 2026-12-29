#!/usr/bin/env python3
"""Model-free checks of the front's streams and starts: a stub worker (ORIGAMI_TEST_WORKER) stands in for the model
process, each front has its own port and data folder, and only requests, stop, start and reload are sent.
Usage: Tests/front-stream-checks.py [.build/debug/origami]"""
import json, os, pathlib, socket, subprocess, sys, tempfile, threading, time

binary = str(pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else '.build/debug/origami').resolve())
checks = 0


def check(condition, message):
    global checks
    assert condition, message
    checks += 1
    print('ok   ', message, flush=True)


WORKER = r"""#!/usr/bin/env python3
import http.server, json, os, sys, time
model = sys.argv[sys.argv.index('--model') + 1] if '--model' in sys.argv else json.load(open([a for a in sys.argv if a.startswith('--config')][0].split('=', 1)[1]))['model']
if model == 'hangs': print('reading the dense weights', file=sys.stderr, flush=True); time.sleep(60)
time.sleep(1)
port = int(sys.argv[sys.argv.index('--port') + 1])
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def answer(self, body, status=200):
        self.send_response(status); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))) or b'{}')
        time.sleep(body.get('hold', 0))
        if 'send' in body:
            self.send_response(200); self.send_header('Content-Type', body['type']); self.send_header('Connection', 'close'); self.end_headers()
            self.wfile.write(body['send'].encode()); self.wfile.flush()
            if body.get('die'): time.sleep(.2); os._exit(1)
            self.close_connection = True; return
        self.answer(json.dumps({'model': model, 'load': self.headers.get('X-Origami-Load-Seconds')}).encode())
    def do_GET(self): self.answer(b'{"status": "ready", "queue": {"busy": false, "queued": 0}}')
http.server.ThreadingHTTPServer(('127.0.0.1', port), H).serve_forever()
"""


class Front:
    def __init__(self, root, name, env=None, **settings):
        self.data = root / name
        self.data.mkdir()
        entries = []
        for model in ('first', 'second', 'hangs'):
            (self.data / (model + '.gguf')).write_bytes(b'GGUF')
            entries.append({'name': model, 'path': str(self.data / (model + '.gguf'))})
        (self.data / 'models.json').write_text(json.dumps({'models': entries}))
        worker = self.data / 'worker.py'
        worker.write_text(WORKER)
        worker.chmod(0o755)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            self.port = sock.getsockname()[1]
        self.config = self.data / 'config.json'
        self.settings = {'data_dir': str(self.data), 'model': 'first', 'context': '32k', 'models_dirs': '[]', 'port': self.port, **settings}
        self.save()
        # The update check asks a closed port, never GitHub.
        env = {k: v for k, v in os.environ.items() if not k.startswith('ORIGAMI_')} | {
            'ORIGAMI_TEST_UPDATE_FEED': 'http://127.0.0.1:1/', 'ORIGAMI_TEST_WORKER': str(worker),
            'ORIGAMI_CONFIG': str(self.config), 'ORIGAMI_DATA_DIR': str(self.data), **(env or {})}
        self.log = open(self.data / 'server.log', 'w+')
        self.process = subprocess.Popen([binary, 'serve', '--config', str(self.config)], env=env, stdout=self.log, stderr=self.log)
        for _ in range(200):
            try:
                socket.create_connection(('127.0.0.1', self.port), timeout=1).close()
                break
            except OSError:
                time.sleep(.05)

    def save(self, **changes):
        self.settings.update(changes)
        self.config.write_text(json.dumps(self.settings))
        self.config.chmod(0o600)

    def ask(self, path, body=None, timeout=60):
        """One request: (status, head, body text, seconds)."""
        data = b'' if body is None else json.dumps(body).encode()
        began = time.time()
        with socket.create_connection(('127.0.0.1', self.port), timeout=timeout) as sock:
            sock.sendall((f'{"GET" if body is None else "POST"} /{path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n'
                          f'Content-Length: {len(data)}\r\n\r\n').encode() + data)
            reply = b''
            while chunk := sock.recv(65536):
                reply += chunk
        head, _, text = reply.decode().partition('\r\n\r\n')
        return int(head.split(' ')[1]), head, text, time.time() - began

    def close(self):
        self.process.terminate()
        try:
            self.process.wait(20)
        except subprocess.TimeoutExpired:
            self.process.kill()
        self.log.close()


def aside(work):
    result = {}
    thread = threading.Thread(target=lambda: result.update(reply=work()), daemon=True)
    thread.start()
    return thread, result


STREAMS = {
    'v1/chat/completions': ('text/event-stream', 'data: {"choices": [{"delta": {"content": "Hel"}}]}\n\n', 'data: [DONE]\n\n',
                            lambda text: '"error"' in text.split('Hel')[-1] and text.endswith('data: [DONE]\n\n')),
    'v1/messages': ('text/event-stream', 'event: message_start\ndata: {}\n\nevent: content_block_delta\ndata: {"t": "Hel"}\n\n',
                    'event: message_stop\ndata: {}\n\n', lambda text: 'event: error\ndata: {' in text and 'message_stop' not in text),
    'v1/responses': ('text/event-stream', 'event: response.output_text.delta\ndata: {"delta": "Hel"}\n\n',
                     'event: response.completed\ndata: {}\n\n', lambda text: 'event: response.failed\ndata: {' in text and 'completed' not in text),
    'api/chat': ('application/x-ndjson', '{"message": {"content": "Hel"}, "done":false}\n', '{"message": {"content": ""}, "done":true}\n',
                 lambda text: 'error' in json.loads(text.splitlines()[-1])),
}

with tempfile.TemporaryDirectory(prefix='origami-streams-') as temporary:
    root = pathlib.Path(temporary).resolve()
    front = Front(root, 'streams', list_models=True, start_on_request=True)
    hung = None
    try:
        status, _, text, _ = front.ask('v1/chat/completions', {})
        load = json.loads(text)['load']
        check(status == 200 and load is not None and .5 < float(load) < 30, f'a request that waited for a load is passed on with its seconds: {load}')
        check(json.loads(front.ask('v1/chat/completions', {})[2])['load'] is None, 'one that did not wait has none')
        for path, (kind, start, end, ended) in STREAMS.items():
            whole = front.ask(path, {'stream': True, 'type': kind, 'send': start + end})
            check(whole[2] == start + end, f'{path}: a whole stream passes unchanged')
            status, _, text, _ = front.ask(path, {'stream': True, 'type': kind, 'send': start, 'die': True})
            check(status == 200 and text.startswith(start) and ended(text), f'{path}: a stream whose model process dies ends with an error event: {text[len(start):][:200]!r}')
            text = front.ask(path, {'stream': True, 'type': kind, 'send': start + start[:-12], 'die': True})[2]
            check(ended(text) and text.startswith(start + start[:-12] + '\n'), f'{path}: one cut inside an event keeps the error event on lines of its own')

        # A stop waits for the running request; one that arrives meanwhile waits for the unload, then starts the model.
        front.ask('v1/chat/completions', {})
        running, held = aside(lambda: front.ask('v1/chat/completions', {'hold': 3}))
        time.sleep(.5)
        check(front.ask('v1/stop', {})[0] in (200, 202, 503), 'a stop is answered at once')
        late, limited = aside(lambda: front.ask('v1/messages', {'origami_time_limit': .5}))
        status, _, text, seconds = front.ask('v1/chat/completions', {})
        running.join(30)
        late.join(30)
        check(held['reply'][0] == 200 and status == 200 and json.loads(text)['model'] == 'first' and seconds > 2,
              f'a request during an unload waits for it and starts the model again ({seconds:.1f} s): {status}')
        status, head, text, _ = limited['reply']
        check(status == 408 and 'X-Should-Retry: false' in head, f'a time limit that passed while it waited is a 408 the SDKs do not retry: {status} {text[:200]}')

        # The model saved while a reload waits for a reply is the one started and named.
        front.save(model='second')
        running, held = aside(lambda: front.ask('v1/chat/completions', {'hold': 3}))
        time.sleep(.5)
        status, _, text, _ = front.ask('v1/reload', {})
        front.save(model='hangs')
        front.save(model='first')
        running.join(30)
        said = front.data.joinpath('server.log').read_text
        for _ in range(100):
            served = [m['origami']['model'] for m in json.loads(front.ask('v1/models')[2])['data'] if m.get('origami', {}).get('running') and m['id'] == m['origami']['model']]
            if said().rstrip().split('\n')[-1].count('starting first') and served: break
            time.sleep(.1)
        check(status == 202 and json.loads(text)['model'] == 'second' and served == ['first'] and 'starting second (' not in said(),
              f'a model saved while a reload waits is started and named: {served}')

        # A load that says nothing is given up, with its last line.
        hung = Front(root, 'hung', env={'ORIGAMI_TEST_START_SILENCE': '2'}, model='hangs')
        status, _, text, seconds = hung.ask('v1/chat/completions', {})
        check(status == 503 and 'said nothing' in text and 'reading the dense weights' in text and seconds < 10,
              f'a load that hangs fails the requests that wait ({seconds:.1f} s): {text[:200]}')
    except Exception:
        for one in (front, hung):
            if one: print((one.data / 'server.log').read_text(), file=sys.stderr)
        raise
    finally:
        front.close()
        if hung: hung.close()
print(f'{checks} front stream checks passed')
