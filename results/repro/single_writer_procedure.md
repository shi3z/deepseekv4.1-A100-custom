# 二重実行防止の手順 (commit / push / メール送信)

背景: 同じ session id の Claude プロセスが並行して動くと、push とメール送信が二重になりうる(2026-12-28 に疑いが出た。
後に、疑った pid は自分自身(CLAUDE_PID)と判明したが、手順は残す)。

手順:
1. commit / push の前: `scripts/single_writer_check.sh`(.git/hooks の pre-commit・pre-push から自動実行)。
   同一 `CLAUDE_CODE_SESSION_ID` で `--resume` している自分以外のプロセスがあれば exit 1 で止める。
2. メール送信の前: `bash scripts/single_writer_check.sh && node ~/.cf-mail/session-bridge.mjs send ...`。
3. push の前: `git fetch && git status -sb` で、他者のコミットが入っていないか見る。
4. 上書き: 意図して無視する場合だけ `SKIP_SINGLE_WRITER=1`(これも記録される)。
5. 適用記録: 実行ごとに `~/.local/state/dsv41/single_writer.log` へ 1 行(時刻・結果 OK/BLOCKED/SKIPPED・session・自分の pid・呼び出し元)。

適用記録(抜粋、2026-12-29): `OK session=09a8758a… me=212248 caller=manual` / pre-commit・pre-push 各回 OK。
BLOCKED は未発生。メール送信前の確認(手順 2)は、今回までは手動で行っていない。
