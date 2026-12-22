"""Publish this curated release to a NEW repository using an authenticated gh CLI.

No passwords or access tokens are accepted by this script. Authentication is
provided by GitHub CLI's existing secure login or the connected environment.
Git Data API calls preserve frozen source-file bytes and do not force-push.
"""
from pathlib import Path
from urllib.parse import quote
import argparse, base64, hashlib, json, re, shutil, subprocess, sys

from configure_repository import configure

ROOT = Path(__file__).resolve().parents[1]
ROOT_FILES = {'README.md', 'REPRODUCIBILITY.md', 'THIRD_PARTY_NOTICES.md', 'CONTRIBUTING.md',
              'LICENSE', 'CITATION.cff', 'pyproject.toml', 'requirements.txt', 'MANIFEST.in',
              '.gitignore', '.gitattributes'}
ROOT_DIRS = {'bifactmem', 'experiments', 'configs', 'docs', 'examples', 'results', 'provenance', 'scripts', 'tests', '.github'}
SKIP_PARTS = {'__pycache__', '.git', '.venv', 'node_modules', 'build', 'dist', 'outputs', 'logs'}


def files():
    found = []
    for p in sorted(ROOT.rglob('*')):
        if not p.is_file(): continue
        rel = p.relative_to(ROOT)
        if any(x in SKIP_PARTS or x.endswith('.egg-info') for x in rel.parts): continue
        if len(rel.parts) == 1:
            if rel.name not in ROOT_FILES: continue
        elif rel.parts[0] not in ROOT_DIRS: continue
        if p.suffix in {'.pyc', '.log'}: continue
        if p.suffix.lower() in {'.pdf', '.zip', '.safetensors', '.sqlite', '.bin'}:
            raise RuntimeError('Excluded artifact in release: ' + rel.as_posix())
        if p.name.startswith('.env') or p.name.lower() in {'hosts.yml', 'credentials.json'}:
            raise RuntimeError('Credential/configuration file must not be published: ' + rel.as_posix())
        if p.stat().st_size > 10 * 1024 * 1024: raise RuntimeError('Unexpected large artifact: ' + rel.as_posix())
        data = p.read_bytes()
        if re.search(rb'(?:github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,})', data):
            raise RuntimeError('Potential account token; refusing to publish: ' + rel.as_posix())
        found.append((rel.as_posix(), data))
    return found


class GitHub:
    def __init__(self, executable): self.exe = executable

    def api(self, endpoint, method='GET', body=None, *, missing_ok=False):
        cmd = [self.exe, 'api', '--method', method, endpoint,
               '-H', 'Accept: application/vnd.github+json', '-H', 'X-GitHub-Api-Version: 2022-11-28']
        payload = None
        if body is not None:
            cmd += ['--input', '-']; payload = json.dumps(body, ensure_ascii=False).encode('utf-8')
        response = subprocess.run(cmd, input=payload, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=ROOT)
        if response.returncode:
            # Show endpoint/status context, never command environment or credentials.
            error = response.stderr.decode('utf-8', errors='replace')
            if missing_ok and ('HTTP 404' in error or 'Not Found' in error): return None
            raise RuntimeError(f'GitHub request failed: {method} {endpoint}. Check the connected account and required repository/Pages permissions.')
        return json.loads(response.stdout) if response.stdout.strip() else {}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name', default='BiFactMem')
    p.add_argument('--owner', help='Defaults to the authenticated GitHub user')
    p.add_argument('--gh', default='gh', help='Path to the authenticated GitHub CLI executable')
    p.add_argument('--publish', action='store_true', help='Create a new public repository and configure Pages')
    args = p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', args.name): p.error('Invalid repository name')
    for command in ([sys.executable, '-m', 'bifactmem', 'verify'], [sys.executable, 'scripts/check_site.py']):
        subprocess.run(command, cwd=ROOT, check=True)
    payload = files()
    print(json.dumps({'release_files': len(payload), 'bytes': sum(len(x) for _,x in payload),
                      'paper_pdfs': 0, 'mode': 'publish' if args.publish else 'local_validation'}, indent=2))
    if not args.publish: return
    exe = shutil.which(args.gh)
    if exe is None: raise RuntimeError('An authenticated GitHub CLI is required; connect GitHub or complete gh auth login securely.')
    gh = GitHub(exe)
    profile = gh.api('user'); owner = args.owner or profile['login']
    if not re.fullmatch(r'[A-Za-z0-9-]+', owner): p.error('Invalid account/organization name')
    repo = owner + '/' + args.name
    existing = gh.api('repos/' + repo, missing_ok=True)
    if existing is not None:
        raise RuntimeError('Repository already exists. Refusing to overwrite it: ' + repo)
    endpoint = 'user/repos' if owner.lower() == profile['login'].lower() else 'orgs/' + owner + '/repos'
    created = gh.api(endpoint, 'POST', {'name': args.name, 'private': False, 'auto_init': True,
        'description': 'BiFactMem: source-grounded shared factual memory under complete-input token budgets'})
    configure('https://github.com/' + repo)
    payload = files()
    branch = created['default_branch']
    if branch != 'main':
        gh.api('repos/' + repo + '/branches/' + quote(branch, safe='') + '/rename', 'POST', {'new_name': 'main'})
        branch = 'main'
    parent = gh.api('repos/' + repo + '/git/ref/heads/' + branch)['object']['sha']
    base_tree = gh.api('repos/' + repo + '/git/commits/' + parent)['tree']['sha']
    tree = []
    for name, data in payload:
        entry = {'path': name, 'mode': '100644', 'type': 'blob'}
        try:
            entry['content'] = data.decode('utf-8')
        except UnicodeDecodeError:
            blob = gh.api('repos/' + repo + '/git/blobs', 'POST',
                          {'encoding': 'base64', 'content': base64.b64encode(data).decode('ascii')})
            entry['sha'] = blob['sha']
        tree.append(entry)
    created_tree = gh.api('repos/' + repo + '/git/trees', 'POST', {'base_tree': base_tree, 'tree': tree})
    identity = {'name': profile['login'], 'email': f"{profile['id']}+{profile['login']}@users.noreply.github.com"}
    commit = gh.api('repos/' + repo + '/git/commits', 'POST', {
        'message': 'Publish BiFactMem research code and project website', 'tree': created_tree['sha'],
        'parents': [parent], 'author': identity, 'committer': identity})
    gh.api('repos/' + repo + '/git/refs/heads/' + branch, 'PATCH', {'sha': commit['sha'], 'force': False})
    pages = gh.api('repos/' + repo + '/pages', 'POST', {'source': {'branch': branch, 'path': '/docs'}})
    remote_tree = gh.api('repos/' + repo + '/git/trees/' + created_tree['sha'] + '?recursive=1')
    remote = {r['path']: r['sha'] for r in remote_tree['tree'] if r['type'] == 'blob'}
    for name, content in payload:
        expected = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
        if remote.get(name) != expected: raise RuntimeError('Uploaded file differs: ' + name)
    print(json.dumps({'repository': created['html_url'], 'commit': commit['sha'],
                      'verified_files': len(payload), 'pages_url': pages.get('html_url'),
                      'pages_status': 'configured; deployment must still be checked'}, indent=2))


if __name__ == '__main__': main()
