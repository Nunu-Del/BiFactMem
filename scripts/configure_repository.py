"""Set public repository URLs without storing account credentials."""
from pathlib import Path
from urllib.parse import urlsplit
import argparse, json, re

ROOT = Path(__file__).resolve().parents[1]


def sync_site_data():
    data = json.loads((ROOT / 'docs/data/site.json').read_text('utf-8'))
    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':'))
    (ROOT / 'docs/data/site-data.js').write_text('window.BIFACTMEM_DATA = ' + payload + ';\n', encoding='utf-8', newline='\n')


def configure(url):
    p = urlsplit(url)
    if p.scheme != 'https' or p.hostname != 'github.com' or p.username or p.password or p.query or p.fragment:
        raise ValueError('Use a public https://github.com/OWNER/REPOSITORY URL without credentials')
    if not re.fullmatch(r'/[A-Za-z0-9-]+/[A-Za-z0-9_.-]+/?', p.path):
        raise ValueError('Expected one account and repository name')
    url = 'https://github.com' + p.path.rstrip('/')
    data_path = ROOT / 'docs/data/site.json'
    data = json.loads(data_path.read_text('utf-8')); data['repository_url'] = url
    data_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')
    citation = ROOT / 'CITATION.cff'
    text = re.sub(r'(?m)^repository-code:.*\n?', '', citation.read_text('utf-8'))
    citation.write_text(text.rstrip() + '\nrepository-code: "' + url + '"\n', encoding='utf-8', newline='\n')
    sync_site_data()
    print('Configured public repository:', url)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--url')
    args = p.parse_args()
    if args.url: configure(args.url)
    else: sync_site_data()
