"""Import the two recorded RA4 sessions; no training or inference is performed."""
import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from zipfile import ZipFile

SESSIONS = {
    'train': 'offline-45189006b0594b7bbb38da061403644a',
    'test': 'offline-fff3da4b9cc24ab2999c5b3dbe76dcf4',
}
ROOT = Path(__file__).resolve().parent
MAP = ROOT / 'clearml_imports.json'


def portable_session(source, dest):
    # ClearML 1.18 removes the stored offline-folder prefix from artifact URIs.
    # Rewrite just that metadata in a temporary ZIP, not the original session.
    with ZipFile(source) as original:
        data = json.loads(original.read('task.json'))
        task_id = data['id']
        if data.get('offline_output_models'):
            raise ValueError('Unexpected offline output model format')
        members = [n for n in original.namelist() if n.startswith('data/') and not n.endswith('/')]
        artifacts = data.get('execution', {}).get('artifacts') or []
        data['offline_folder'] = str(dest.parent.resolve() / 'portable' / task_id)
        prefix = os.path.join(data['offline_folder'], 'data/')
        for artifact in artifacts:
            uri = str(artifact.get('uri', '')).replace('\\', '/')
            matches = [n for n in members if uri == n or uri.endswith('/' + n)]
            if len(matches) != 1:
                raise ValueError(f'Cannot locate artifact {artifact.get("key")}')
            name = matches[0]
            raw = original.read(name)
            if hashlib.sha256(raw).hexdigest() != artifact['hash']:
                raise ValueError(f'Invalid SHA-256: {name}')
            artifact['uri'] = prefix + name[len('data/'):]
        with ZipFile(dest, 'w') as rewritten:
            for info in original.infolist():
                content = (json.dumps(data, ensure_ascii=True).encode('utf-8')
                           if info.filename == 'task.json' else original.read(info.filename))
                rewritten.writestr(info, content)
        return task_id, [a['key'] for a in artifacts]


def save_mapping(mapping):
    temp = MAP.with_suffix('.tmp')
    temp.write_text(json.dumps(mapping, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(MAP)
    lines = ['# ClearML', '', 'Проект: Texture Classification. Записи получены импортом оригинальных офлайн-сеансов; обучение и тестирование не повторялись.', '', '| Запуск | Исходный ID | Online ID / ссылка |', '|---|---|---|']
    for key, oid in SESSIONS.items():
        row = mapping.get(key, {})
        link = f'[{row["online_id"]}]({row["url"]})' if row.get('url') else row.get('online_id', 'Импорт не подтверждён')
        lines.append(f'| {key} | `{oid}` | {link} |')
    lines += ['', 'В API сохраняется исходный offline-ID обучения: он входит в зафиксированный файл весов. Online-ID выше — соответствующая импортированная задача. Сессии ZIP хранятся отдельно. Проверьте доступ преподавателя к проекту и возможность открыть артефакты.']
    (ROOT / 'CLEARML.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--session', choices=['train', 'test', 'all'], default='all')
    args = parser.parse_args()
    mapping = json.loads(MAP.read_text(encoding='utf-8')) if MAP.exists() else {}
    if not args.check_only:
        os.environ.pop('CLEARML_OFFLINE_MODE', None)
        from clearml import Task
        Task.set_offline(False)
    for key, expected_id in SESSIONS.items():
        if args.session != 'all' and key != args.session:
            continue
        source = ROOT / 'sessions' / (expected_id + '.zip')
        with tempfile.TemporaryDirectory(prefix='clearml-portable-') as tmp:
            dest = Path(tmp) / 'session.zip'
            offline_id, artifacts = portable_session(source, dest)
            assert offline_id == expected_id
            print(f'{key}: {offline_id}; checked artifacts: {artifacts}', flush=True)
            if args.check_only:
                continue
            if key not in mapping:
                online_id = Task.import_offline_session(session_folder_zip=str(dest))
                if not online_id or str(online_id).startswith('offline-'):
                    raise RuntimeError('No online task ID. Check server before retrying.')
                mapping[key] = {'offline_id': offline_id, 'online_id': str(online_id)}
                save_mapping(mapping)
            online_id = mapping[key]['online_id']
            print(f'Online ID: {online_id}', flush=True)
            task = Task.get_task(task_id=online_id)
            mapping[key]['url'] = task.get_output_log_web_page()
            save_mapping(mapping)
            for name in artifacts:
                item = task.artifacts.get(name)
                url = item.url if item else 'MISSING'
                print(f'Artifact {name}: {url}', flush=True)
                if not item or not url or url.startswith(('file:', 'C:', '/')) or 'clearml-portable' in url:
                    print('WARNING: artifact URL not verified as remote. Check the web UI.', flush=True)
    if not args.check_only:
        print('Saved CLEARML.md and clearml_imports.json', flush=True)


if __name__ == '__main__':
    main()
