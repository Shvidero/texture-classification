# Независимый пересчёт уже сохранённых ответов. Не читает фотографии и не делает инференс.
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def audit(split, folder, model_sha):
    ref = read(folder / f'{split}.json')
    assert ref['split']==split and ref['model_sha256']==model_sha
    with (folder/f'{split}_predictions.csv').open(encoding='utf-8-sig', newline='') as f:
        preds = list(csv.DictReader(f))
    expected = read('split.json')[split]['files']
    assert [r['file'] for r in preds]==[r['file'] for r in expected]
    assert all(r['target']==r['file'].split('/')[0] for r in preds)
    classes = sorted(set(r['target'] for r in preds))
    assert len(classes)==47 and all(r['prediction'] in classes for r in preds)
    true = Counter(r['target'] for r in preds)
    guessed = Counter(r['prediction'] for r in preds)
    hit = Counter(r['target'] for r in preds if r['target']==r['prediction'])
    good = sum(hit.values())
    accuracy = good / len(preds)
    f1 = sum(2 * hit[c] / (true[c] + guessed[c]) for c in classes) / len(classes)
    cm = Counter((r['target'],r['prediction']) for r in preds)
    with (folder/f'{split}_confusion.csv').open(encoding='utf-8-sig',newline='') as f:
        m = list(csv.reader(f))
    assert m[0][1:]==classes and [r[0] for r in m[1:]]==classes
    assert all(int(m[i+1][j+1])==cm[c,d] for i,c in enumerate(classes) for j,d in enumerate(classes))
    assert ref['metrics']['correct']==good and ref['metrics']['total']==len(preds)
    assert abs(ref['metrics']['accuracy']-accuracy)<1e-12
    assert abs(ref['metrics']['macro_f1']-f1)<1e-12
    print(f'{split}: {good}/{len(preds)}, Accuracy {accuracy:.6f}, Macro F1 {f1:.6f}')
    return dict(correct=good,total=len(preds),accuracy=accuracy,macro_f1=f1,threshold_met=min(accuracy,f1)>=.75)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Запустите без -O для проверки данных')
    lock = read('checks/protocol.json')
    for filename,digest in lock['sha256'].items():
        assert sha(filename)==digest,filename
    model_sha = sha('weights/texture.pt')
    for s,folder in [('val','texture'),('test','test_texture')]:
        audit(s,Path('checks')/folder,model_sha)
    print("OK. CSV, матрицы ошибок, веса и протокол совпадают.")

