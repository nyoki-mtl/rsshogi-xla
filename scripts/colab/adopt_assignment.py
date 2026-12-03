"""応答待ちで失敗した colab new の割り当てを、分離した状態ファイルへ引き継ぐ。

colab CLI の Python 環境で実行する。

    adopt_assignment.py snapshot <file>
    adopt_assignment.py adopt <config> <name> <accelerator> <file>

snapshot は colab new の前に、その時点の全ての割り当ての endpoint を file へ書く。
adopt は、指定した accelerator の割り当てのうち file に無いもの、つまり colab new の後に
現れたものがちょうど 1 件ある場合だけ、それを config の状態ファイルへ name として記録する。
候補が 0 件なら終了コード 1、2 件以上なら終了コード 2 で終了する。
別の作業が同じ間に同じ機種を確保すると候補が 2 件以上になり、引き継がない。
"""

import os
import sys

from colab_cli.common import State
from colab_cli.state import SessionState


def snapshot(path: str) -> int:
    endpoints = [a.endpoint for a in State().client.list_assignments()]
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(f"{endpoint}\n" for endpoint in endpoints)
    return 0


def adopt(config_path: str, name: str, accelerator: str, snapshot_path: str) -> int:
    with open(snapshot_path, encoding="utf-8") as f:
        before = {line.strip() for line in f if line.strip()}
    state = State()
    state.config_path = os.path.expanduser(config_path)
    candidates = [
        a
        for a in state.client.list_assignments()
        if a.accelerator.value == accelerator and a.endpoint not in before
    ]
    if not candidates:
        return 1
    if len(candidates) > 1:
        endpoints = ", ".join(a.endpoint for a in candidates)
        print(f"multiple new {accelerator} assignments: {endpoints}", file=sys.stderr)
        return 2
    a = candidates[0]
    state.store.add(
        SessionState(
            name=name,
            token=a.runtime_proxy_info.token,
            url=a.runtime_proxy_info.url,
            endpoint=a.endpoint,
            token_expires_at=a.runtime_proxy_info.expires_at(),
            variant=a.variant.name,
            accelerator=a.accelerator.value,
            machine_shape=a.machine_shape.name,
        )
    )
    print(f"adopted {a.endpoint} as {name}")
    return 0


def main() -> int:
    command, args = sys.argv[1], sys.argv[2:]
    if command == "snapshot":
        return snapshot(*args)
    if command == "adopt":
        return adopt(*args)
    print(f"unknown command: {command}", file=sys.stderr)
    return 64


if __name__ == "__main__":
    sys.exit(main())
