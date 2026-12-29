# decode 速度 (mtp3, temp 0, max_tokens 400, /metrics ゲート) — 暫定・ばらつきの原因は未特定

判定: 開始前に engine_phase=idle かつ active_decode_slots=0 が5秒続くまで待つ。実行中は0.25秒ごとに /metrics を取得し、スロット数>batch、自分の初トークン後の他者 prefill、(batch1のみ)トークン間隔>1sがあれば contended。batch4 の間隔は自分の4本の逐次 prefill による自己要因なので判定に使わない。生ログ: decode_audit_gated.jsonl。

| batch | prompt | 試行 | clean | contended | clean 中央値 [Q1–Q3] tok/s | clean 最小–最大 |
|---|---|---|---|---|---|---|
| 1 | code | 6 | 5 | 1 | 63 [53–84] | 50–86 |
| 1 | prose | 6 | 6 | 0 | 45 [29–55] | 18–58 |
| 1 | count | 6 | 5 | 1 | 82 [71–99] | 60–106 |
| 4 | code | 6 | 6 | 0 | 119 [85–144] | 76–152 |
| 4 | prose | 6 | 6 | 0 | 69 [55–89] | 54–103 |
| 4 | count | 6 | 6 | 0 | 170 [144–199] | 128–200 |

## ばらつきの切り分け (decode_audit_gpu_ttft.jsonl: batch1, prose/code 各8回, 出力は全て400トークン)

- GPU 要因ではない: SM クロックは全試行 1410 MHz(最小値も同じ)、温度 51〜53℃、スロットル理由 0、電力は遅速で差なし(相関 +0.17/+0.22)。
- 出力長要因ではない: 全試行 400 トークン。先頭8チャンクを除いた定常区間 tok/s は全体 tok/s とほぼ同じ(prose 35〜55、code 45〜81)。
- 遅い試行は TTFT も長い(0.55〜0.75 s → 1.0〜1.6 s)。定常 tok/s と TTFT の相関 prose -0.45, code -0.83。1分ロードアベレージとは相関なし(-0.04/+0.08)。
- 解釈: prefill/スケジューリングと decode の両方に効く断続的な停滞(ホスト側の競合、ただし未特定)。確定には排他時間帯での取り直しが必要。
- 本表の値は他者の稼働が不明な共有ホスト上のもので、代表値ではなく「実運用での目安」として読むこと。

## 再集計の照合と batch 4 の基準

- 生ログ `decode_audit_gated.jsonl` から、本表の判定規則(下記)で再集計し、試行数・clean 数・中央値・Q1–Q3 が全6行で表と一致することを確認した(2026-12-29)。
- 規則: clean = スロット数が batch 以下 かつ 自分の初トークン後に他者 prefill が見えない かつ (batch 1 のみ)トークン間隔 ≤ 1 s。
- batch 4 の18回は、トークン間隔を含む旧基準だと全て contended になる(理由は全て token-gap のみ、最大スロット数は全て 4、他者 prefill は 0)。
  間隔の大半は自分の4本が順に prefill される自己要因と推定して除外したが、**これは実証していない**(prose の最大間隔は 13.6 s)。
  確定には、各ストリームの初トークン時刻と間隔の発生位置(先頭か途中か)を記録する必要がある。

## token-gap と他者 prefill の対応 (decode_audit_contended_gaps.jsonl, 2026-12-29, 他クライアント稼働中・batch1 prose 12回)

アイドルを待たず(`--wait-idle 0`)、各回の前後の /metrics、0.5 s 超のトークン間隔の発生位置、その時点の engine_phase と active_decode_slots を記録した。

- 12回すべてで他者の要求が並行していた(foreign_requests 1〜5、最大スロット数 3)。速度は 4〜20 tok/s、TTFT は 0.6〜1.4 s(初回のみ 16.8 s)。
- 0.5 s 超の間隔のうち、`phase_then` に `prefill` を含まないのは 1 件だけ(1.5 s 付近の 0.53 s)。他の間隔(3.5〜62 s)は全て `prefill` が同時刻に観測された。
- 解釈: 他クライアントの長い prefill 中は、全スロットの decode が止まる(prefill が decode と交互に走らず、先頭で塞ぐ)。
  clean 判定の低速モード(4〜5 tok/s)と、clean 内のばらつきも、同じ機構(短時間の他者 prefill がポーリング間に入る)で説明できる可能性が高い。ただし clean 内の分は未実証。
- 示唆: 共有運用での体感速度は、decode 性能よりも他者の prefill による停止で決まる。prefill をチャンク単位で decode と交互に走らせる改善が効く可能性がある(未検証)。
