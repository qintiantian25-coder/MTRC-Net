import json
import os

import numpy as np


def jsonable(o):

    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.str_):
        return str(o)
    if o is None or isinstance(o, (bool, int, float, str)):
        return o
    raise TypeError(f'jsonable 不认识的类型：{type(o).__name__}（禁止用 default=str 掩盖）')


def dump_json(path, obj, indent=2):

    data = jsonable(obj)
    tmp = str(path) + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)
    os.replace(tmp, path)
    return data


def roundtrip_bool_audit(path, bool_paths=()):


    with open(path, encoding='utf-8') as f:
        doc = json.load(f)

    def walk(node, parts, trail):
        if not parts:
            yield trail, node
            return
        head, rest = parts[0], parts[1:]
        if head == '*':
            if isinstance(node, dict):
                for k, v in node.items():
                    yield from walk(v, rest, f'{trail}.{k}')
            elif isinstance(node, list):
                for i, v in enumerate(node):
                    yield from walk(v, rest, f'{trail}[{i}]')
            return
        if isinstance(node, dict) and head in node:
            yield from walk(node[head], rest, f'{trail}.{head}')

    problems = []
    for p in bool_paths:
        found = False
        for trail, v in walk(doc, p.split('.'), ''):
            found = True
            if not isinstance(v, bool):
                problems.append(f'{p} -> {trail or p} 是 {type(v).__name__}：{v!r}'
                                f'（应为真正的 bool）')
        if not found:
            problems.append(f'{p}: 路径不存在')
    return (not problems), problems
