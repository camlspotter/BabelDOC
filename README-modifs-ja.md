# BabelDOC + 日本語対応

## 使用方法

オリジナルに準じます:

```shell
% uv run babeldoc \
    -li en -lo jp \
    --openai \
    --openai-api-key OPENAI_KEY \
    --force-font sans-serif \
    --files input.pdf
```

## マルチコラム対応

BabelDOC や他の翻訳器ではテキストをブロック単位で翻訳します。そのため、2-columns テキストで、一文章が二つのコラムに渡る場合、正しい訳出ができません。このブランチでは英文が2つのブロックにまたがっていると思われる場合、それを一つにして翻訳し、その後訳文を元のブロックに按分する hack を入れています。大抵うまくいきますが、いかない場合もあります。

## プロンプト

日本語常体(だ。である。)向けにプロンプトを修正してあります。

## フォント

### Serif/sans-serif フォント選択の workaround

PyMuPDF は serif/sans-serif の認識がおかしい場合があり、その workaround として `--force-font serif/sans-serif` オプションを追加しています。

### 使用する日本語フォントの変更

BIZ UD フォントを日本語に使用しています。

- BIZUDGothic-Regular.ttf
- BIZUDGothic-Bold.ttf
- BIZUDMincho-Regular.ttf
- BIZUDMincho-Bold.ttf

日本語でない文字については、以下のフォントを利用します:

- NotoSans-Regular.ttf
- NotoSans-Bold.ttf

これらのフォントは自動的にダウンロードされます。

## Font subsetting バグの対応

PyMuPDF の font subsetting にバグがあるようで、元の文章部分のフォント情報が一部欠落します。その問題に対処するために、`fonttoolsl` を利用した subsetting を使っています。

## Docker で GUI を起動

`.env.example` を参考に、プロジェクト直下の `.env` に
`OPENAI_API_KEY` を設定します（既存の `.env` は上書きしないでください）。

```shell
docker compose up -d --build
docker compose logs -f
```

ブラウザで http://localhost:5006 を開きます。ポートは `.env` の
`BABELDOC_PORT` で変更できます。既定ではローカルホストに公開します。
外部から接続する場合は `BABELDOC_HOST=0.0.0.0` を指定します。

モデル・フォント・翻訳キャッシュはホストの `_data/cache/`、ログは `_log/` に保存します。
共有ネットワーク名は `.env` の必須設定 `NETWORK_NAME` で指定します
（例: `rois_at_home`）。起動前にそのネットワークが存在する必要があります。
同じネットワーク内のサービスからは `http://babeldoc:5006` で接続できます。
初回の翻訳ではモデル・フォントのダウンロードに時間がかかります。
生成PDFはコンテナ内の一時ディレクトリを経由してGradioに渡し、
入力・出力のGradioキャッシュは7日経過後、1時間ごとのチェックで削除します。
コンテナの再作成時にはGradioキャッシュは失われます。
APIキーは実行時に渡し、イメージには含めません。

停止するには `docker compose down` を実行します。

### 翻訳モデルの設定

GUIのモデルとreasoning effortは `.env` で指定できます。

```dotenv
OPENAI_MODEL=gpt-4.1-nano
OPENAI_REASONING_EFFORT=
```

reasoning対応モデルを使う場合は、そのモデルが対応する値
（例: `low`、`medium`、`high`）を `OPENAI_REASONING_EFFORT` に指定します。
空欄の場合はAPIへ送信しません。モデル名とreasoning設定は翻訳キャッシュの区別にも使います。
reasoning設定時は `temperature` を送信しません。
変更後は `docker compose up -d --force-recreate` で反映します。

### サブパスで公開

リバースプロキシ経由で `/babeldoc/` に公開する場合は `.env` に設定します。

```dotenv
BABELDOC_ROOT_PATH=/babeldoc
```

`docker compose up -d --force-recreate` で反映します。
プロキシは `/babeldoc/` を取り除いて `http://babeldoc:5006/` へ転送します。
例えば同じ共有ネットワークのnginxでは、末尾の `/` を含めて設定します。

```nginx
location /babeldoc/ {
    proxy_pass http://babeldoc:5006/;
    proxy_set_header Host $host;
    proxy_set_header X-Forwarded-Proto $scheme;
    proxy_buffering off;
    proxy_read_timeout 600s;
    client_max_body_size 100m;
}
```

サブパスを使わずホストのポートへ直接接続する場合は
`BABELDOC_ROOT_PATH` を空欄に戻します。
