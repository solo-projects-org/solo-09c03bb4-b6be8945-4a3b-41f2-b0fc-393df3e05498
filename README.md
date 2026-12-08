# NV12 批量裁窗 → RGB float32 NCHW 张量服务（含单步训练 API）

多台质检相机共用一个复判模型：各相机把带帧号的 NV12 原始帧（含宽高与 Y/UV 行步长）
发给本服务，每个裁窗携带帧号与工件号且裁窗等大；服务用 **C++ 融合内核**批量完成
NV12 → RGB、BT.601 有限范围转色、归一化，输出 **float32 / RGB 顺序 / NCHW** 张量，
并严格按裁窗请求顺序回传张量与工件号。

在张量制备服务之外，本仓库新增**单步训练 API `POST /v1/train/step`**：接收同一旧 JSON
格式的 NV12 帧与等大裁窗，外加每件 0/1 标签、线性分类头初始权重/偏置、学习率与微批
上限 K；每件取初始线性头最高分的有效视角（同分取请求中靠前的窗，整窗越界不计），按工件
等权计算 BCE 并以 **float64 做一次 SGD**，返回损失、新参数与每件选中窗序号；微批路径
一次最多转换 K 窗、裁片像素驻留最多 K 张，并记录裁片驻留峰值、裁窗转换总数与临时文件
峰值。该路径与 CPU PyTorch 整批参考在 K=1 和短尾批 K=4 下逐项差 ≤ 1e-6（实测 ULP 级）。

- FastAPI 接收（JSON + base64，或 multipart 原始平面分片）
- C++17 共享库 `libnv12batch.so`，经 ctypes 调用；热路径**不生成整帧 RGB 中间图**
- 固定夹具含稀疏窗、重叠窗、奇数起点、越界窗、行尾填充垃圾字节、重复几何
- 同机预热后与「C++ 先转整帧再裁窗」基线**逐值比对（2,257,920 值 0 差异）**，
  报告两路原生耗时与峰值临时内存（扣除输入平面与最终张量）
- 训练 API 自带确定性交错+同分+越界小样，K=1 / K=4(短尾) 与 CPU PyTorch 整批对照 PASS
- Docker Compose 一键启动 API，`bench` profile 运行原生基准，`train-example` profile
  运行训练 API 调用示例

## 目录结构

```
app/                 FastAPI 服务
  main.py            路由 / JSON+multipart 分发 / 训练路由 / 错误处理 / 健康检查
  schemas.py         请求/响应模型（base64 字符串与原始字节都接受；训练字段多别名）
  service.py         整批校验、帧号/平面长度核对、编排与计时（帧/裁窗校验供训练复用）
  training.py        单步训练：float64 NV12 转换、视角选择、K 微批+临时落盘、
                     等权 BCE、一次 float64 SGD、驻留/转换/临时文件指标
  native.py          ctypes 绑定 + C ABI 结构
  reference.py       独立 NumPy 参考实现（仅测试用，float32 转换语义）
cpp/
  color.h           共享 BT.601 有限范围公式与 UV 坐标映射（两路同一份）
  nv12_core.h/.cpp  C ABI：融合路径 nv12_convert_fused + 整帧基线 nv12_convert_baseline
  bench.cpp         固定夹具基准：预热/计时/逐值比对/内存统计/JSON 报告
tools/
  generate_fixture.py   确定性夹具生成器（纯标准库）
  train_sample.py       训练对照小样生成器（交错/同分/越界/短尾，种子 20261208）
  torch_ref.py          独立 CPU PyTorch float64 整批参考（仅校验用，服务不依赖 torch）
  verify_train_parity.py K=1/K=4 对拍 + 回滚场景 + 指标核对 -> reports/train_parity_report.json
examples/
  call_api.py        转换接口可调用示例（纯标准库，加载夹具→POST→解码→校验顺序/数值）
  curl_example.sh    转换接口 curl 示例（使用 fixtures/sample_request.json）
  train_step_example.py  训练接口可调用示例（纯标准库，打印损失/选中窗/指标）
  train_curl_example.sh 训练接口 curl 示例（K=4 短尾样例 + 缺标签回滚演示）
tests/               pytest：API 契约、NumPy 逐值 parity、拒绝场景、multipart、
                     基准契约、训练语义/回滚/微批指标、PyTorch 1e-6 对拍（无 torch 自动 skip）
scripts/             build_native.sh / run_bench.sh / selftest.sh / run_train_parity.sh
fixtures/            生成的固定夹具（manifest.json、bench_manifest.tsv、
                     sample_request.json、train_sample_request.json、frames/*.y|*.uv）
reports/             benchmark_report.json（原生基准）、train_parity_report.json（训练对拍）
requirements.txt     运行时依赖（含 numpy；训练路径使用 float64 NumPy）
requirements-dev.txt 测试依赖（numpy/pytest/httpx）
requirements-train-verify.txt  可选：CPU PyTorch 对拍依赖说明
Dockerfile           多阶段：g++ 编译原生产物 → python:3.11-slim 运行
docker-compose.yml   api 服务 + bench(profile) + train-example(profile) 一次性示例
Makefile             make lib / bench / fixture / test / train-fixture / train-parity /
                     selftest / run
```

## 关键语义约定（与实现、测试、基准三方一致）

1. **帧约束**：`width`、`height` 必须为偶数；`y_stride >= width`、`uv_stride >= width`。
2. **平面长度契约**：Y 平面字节数必须恰为 `height * y_stride`；UV 平面（`height/2` 行）
   必须恰为 `(height/2) * uv_stride`。长度不符或帧号找不到 → **整批拒绝（400）**，
   不产生任何部分张量。
3. **行尾填充**：只按 `row * stride + pixel` 索引有效像素列，stride 多出的填充字节
   （夹具中填 `0xAA/0xDE` 垃圾）永远不会被当作像素。
4. **UV 取样与奇数起点**：NV12 为 4:2:0、左上共址。输出像素对应的原帧坐标为
   `(sx=x+i, sy=y+j)`，其 UV 对取 `UV[floor(sy/2)*uv_stride + floor(sx/2)*2 .. +1]`
   （NV12 交错顺序 U 在前、V 在后）。即 **UV 按所选原帧坐标取样**；裁窗起点为奇数时
   不做偶数对齐，而是自然改变裁窗网格的色度相位。
5. **越界填 0**：`sx/sy` 落在帧外的输出像素，RGB 三个通道精确写 `0.0f`
   （不是 Y=16 转出的黑）。
6. **转色公式**（BT.601 有限范围，float）：
   ```
   R = 1.164*(Y-16) + 1.596*(V-128)
   G = 1.164*(Y-16) - 0.392*(U-128) - 0.813*(V-128)
   B = 1.164*(Y-16) + 2.017*(U-128)
   ```
   先逐通道夹到 `[0,255]`，再乘 `1/255` 得到 `[0,1]` float32。
7. **输出布局**：`tensor_shape = [N, 3, H, W]`（N=裁窗数，H/W=统一裁窗高宽），
   通道顺序 RGB，每个裁窗内部平面顺序 R、G、B；第 0 维与响应 `workpiece_ids`
   都严格等于请求中 `crops` 的顺序。

## 用 Docker Compose 启动

```bash
# 构建并启动 API（监听 8000）
docker compose up --build api
# 健康检查
curl -s http://localhost:8000/healthz

# 另开终端：可调用示例（容器外宿主执行，示例纯标准库）
python3 examples/call_api.py --base-url http://localhost:8000
bash examples/curl_example.sh

# 单步训练 API 示例（K=1 与 K=4 短尾样例；样例夹具已随仓库提供）
python3 examples/train_step_example.py --base-url http://localhost:8000 --k 1
python3 examples/train_step_example.py --base-url http://localhost:8000 --k 4
bash examples/train_curl_example.sh
# 或用 Compose 的一次性 train-example profile（在 compose 网络内访问 api）：
docker compose --profile train-example run --rm train-example
```

> 训练对拍所需的 CPU PyTorch **不进 API 镜像**（服务只用 numpy + 标准库）；
> 对拍在宿主/CI 用 `requirements-train-verify.txt` 说明的 torch 环境运行，
> 见上文「与 CPU PyTorch 整批对照」与 `scripts/run_train_parity.sh`。

运行原生基准（融合路径 vs 整帧基线，报告写入宿主 `./reports/benchmark_report.json`）：

```bash
docker compose --profile bench run --rm bench
cat reports/benchmark_report.json
```

> 说明：本仓库两轮交付的实测均在无 Docker 守护进程、也无 docker 二进制的沙箱中
> 完成，Dockerfile/compose 的构建与运行步骤均用等价原生命令验证（g++ 12 编译、
> 与镜像内相同的 Python 3.11 / 钉版本依赖、uvicorn 实跑、compose YAML 解析与
> 服务名/命令核对）；训练 API 另以真实 uvicorn HTTP + CPU PyTorch 对拍验证。
> 有 Docker 的环境请先执行一次 `docker compose up --build api` 复核，详见
> [DELIVERY.md](DELIVERY.md) 的“未完成项/限制”。

## 本地原生构建与自测（不依赖 Docker）

```bash
# 1) C++ 共享库 + 基准二进制
make lib bench-bin
# 2) 生成固定夹具（已随仓库提供生成产物，可重复生成）
python3 tools/generate_fixture.py
# 3) 原生基准（逐值比对 + 耗时 + 峰值内存 → reports/benchmark_report.json）
make bench
# 4) Python 依赖（建议虚拟环境）
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
# 5) 全部测试（33 例；训练 torch 对拍在安装 torch 后自动启用）
make test PYTHON=python3
# 5b) 训练小样夹具 + PyTorch 1e-6 对拍（需先 pip install torch --index-url .../cpu）
make train-fixture
PYTHON=python3 bash scripts/run_train_parity.sh
# 或一键全流程（构建+夹具+基准+pytest+真实 uvicorn+转换/训练示例+可选 torch 对拍）
PYTHON=python3 bash scripts/selftest.sh
# 6) 直接启动服务
make run            # 或：PYTHONPATH=. python3 -m uvicorn app.main:app --port 8000
```

## API 契约

### `POST /v1/nv12/batch-crops`（别名：`/api/v1/nv12/batch-crops`、`/v1/convert`、
`/api/convert`、`/convert`）

**JSON 请求**（`y`/`uv` 为标准 base64 的原始平面字节）：

```json
{
  "frames": [
    {
      "frame_id": "cam-a-f1",
      "width": 320, "height": 240,
      "y_stride": 320, "uv_stride": 320,
      "y": "<base64, 长度 240*320>",
      "uv": "<base64, 长度 120*320>"
    }
  ],
  "crops": [
    {"frame_id": "cam-a-f1", "workpiece_id": "WP-001",
     "x": 1, "y": 1, "width": 224, "height": 224}
  ]
}
```

**200 响应**：

```json
{
  "ok": true,
  "batch_size": 1,
  "channels": 3,
  "layout": "NCHW",
  "color_order": "RGB",
  "dtype": "float32",
  "crop_shape": [224, 224],
  "tensor_shape": [1, 3, 224, 224],
  "workpiece_ids": ["WP-001"],
  "tensor_b64": "<base64；解码后为小端 float32，长度 N*3*H*W*4 字节>",
  "tensor_bytes": 602112,
  "native_ms": 11.9,
  "conversion": "BT.601 limited-range; ..."
}
```

解码张量（Python）：

```python
import base64, numpy as np
t = np.frombuffer(base64.b64decode(resp["tensor_b64"]), dtype=np.float32)
t = t.reshape(resp["tensor_shape"])          # [N,3,H,W], RGB, 值在 [0,1]
```

**multipart 方式**：表单字段 `meta` 为上述不含平面字节的 JSON
（frames 元数据 + crops），每个帧上传两个文件分片，文件名约定
`<frame_id>.y` / `<frame_id>.uv`（也支持字段名 `y_<frame_id>` / `uv_<frame_id>`，
或在 meta 帧对象里用 `y_part`/`uv_part` 指定字段名）。

**错误响应**（整批拒绝，`HTTP 400`，结构统一）：

```json
{"ok": false, "error": {"code": "FRAME_NOT_FOUND",
  "message": "裁窗 WP-... 引用的帧号 'xxx' 不在本批 frames 中；整批退回",
  "details": {"frame_id": "xxx", "known_frame_ids": ["..."]}}}
```

错误码：`BAD_JSON` / `BAD_DIMENSIONS`（宽高非偶数）/ `BAD_STRIDE` /
`PLANE_LENGTH_MISMATCH`（含 expected/actual 字节数）/ `DUPLICATE_FRAME_ID` /
`CROP_SIZE_MISMATCH`（裁窗不等大）/ `FRAME_NOT_FOUND` / `BATCH_TOO_LARGE`(413) /
`UNSUPPORTED_CONTENT_TYPE`(415) / `BAD_MULTIPART*` / `NATIVE_CONVERSION_FAILED`(500)。
Pydantic 结构错误返回标准 422。

### `GET /healthz`

返回 `{"status":"ok", ..., "native_library":"/app/build/libnv12batch.so"}`，
供 Docker healthcheck 与编排探活。

## 单步训练 API：最佳视角选择 + float64 线性头 SGD

有些缺陷只在一个角度可见，而复判样本只有工件级标签。`POST /v1/train/step`
（别名 `/api/v1/train/step`、`/v1/train-step`、`/v1/train`、`/api/train/step`、
`/train/step`）在**旧 JSON 接口格式**的 `frames` + 等大 `crops` 之外，接收每件
工件的 0/1 标签与线性分类头参数，完成「选视角 → 等权 BCE → 一次 SGD」。

### 请求

```json
{
  "frames": [ { "frame_id": "tf-a", "width": 48, "height": 48,
                "y_stride": 48, "uv_stride": 48,
                "y": "<base64>", "uv": "<base64>" } ],
  "crops": [
    {"frame_id": "tf-a", "workpiece_id": "WP-A", "x": 2, "y": 2,
     "width": 16, "height": 16}
  ],
  "labels": {"WP-A": 1, "WP-B": 0},
  "weights": [ 0.012, -0.034, "... 共 3*16*16=768 个 float64 语义值" ],
  "bias": 0.05,
  "learning_rate": 0.1,
  "micro_batch_k": 4
}
```

字段别名（同一语义，便于不同调用方）：`labels` ← `workpiece_labels` /
`label_map` / `y`，值也接受 `[{"workpiece_id":"WP-A","label":1}]` 列表；
`weights` ← `weight` / `initial_weights` / `head_weights` / `w` / `W`；
`bias` ← `bias0` / `b` / `intercept`；`learning_rate` ← `lr` / `eta`；
`micro_batch_k` ← `microbatch_k` / `micro_batch_size` / `k` / `K`（缺省 =
裁窗总数，即单个微批）。`learning_rate` 必填且 ≥ 0，`K` 为 ≥1 整数。

### 语义约定（与 `app/training.py`、测试、PyTorch 参考三方一致）

1. **复用同一套 NV12 信封校验**：帧号唯一/存在、宽高偶数、stride ≥ 宽、
   平面长度严格等于 `h*y_stride` 与 `(h/2)*uv_stride`、裁窗等大；违例返回
   与转换接口相同的结构化 400（`FRAME_NOT_FOUND` / `PLANE_LENGTH_MISMATCH` /
   `CROP_SIZE_MISMATCH` …）。
2. **float64 像素与展平顺序**：训练转换沿用第 4–6 条转色/取样/零填语义，但全程
   float64 计算（BT.601 有限范围系数、夹 `[0,255]`、`/255`）。特征向量为
   `RGB` 三通道平面按行主序拼接，长度 `3*H*W`，与把 NCHW `[3,H,W]` 张量
   `reshape(-1)` 完全同序。
3. **有效视角 = 裁窗矩形与帧矩形有交集**。整窗越界
   （`x+w<=0` 或 `x>=width` 或 `y+h<=0` 或 `y>=height`，含负起点整窗落在帧外）
   的窗**不计入**候选；部分越界窗仍有效，越界像素按既有约定精确为 0。
4. **每件取最高分有效视角**：`z_j = w0·x_j + b0`（初始头、float64），取
   `argmax`；裁窗按请求顺序升序遍历且仅在严格更大时替换当前最优，因此**完全同分
   取请求中靠前的窗**。
5. **整步原子退回**：任一出现在 `crops` 中的工件缺标签 → `LABEL_MISSING`；
   标签值非 0/1 → `LABEL_VALUE_INVALID`；权重长度 ≠ `3*H*W` 或含非有限值 →
   `WEIGHTS_SHAPE_MISMATCH` / `WEIGHTS_INVALID`；有标签工件没有任何有效视角 →
   `NO_VALID_VIEW`。这些检查全部在转换与临时文件创建之前完成；错误响应不含
   `loss`/`weights`，服务无状态、不持久化参数，即「整步退回，不给新参数」。
6. **按工件等权 BCE + 一次 SGD（float64）**：设工件数 P、选中窗特征
   `x_p`、标签 `y_p`，
   ```
   L   = (1/P) Σ_p BCE_with_logits(z_p, y_p),          z_p = w0·x_p + b0
   g_w = (1/P) Σ_p (σ(z_p) - y_p) x_p
   g_b = (1/P) Σ_p (σ(z_p) - y_p)
   w'  = w0 - lr * g_w,          b' = b0 - lr * g_b
   ```
   BCE/σ 用稳定公式（与 `F.binary_cross_entropy_with_logits` 同式族）。

### 微批路径、驻留上限与临时文件指标

- 裁窗按请求顺序切成大小 ≤ K 的微批；每批一次性分配 `(b, 3HW)` float64 块
  （**驻留裁片像素 ≤ K 张**），逐窗转换写入该块，随即用初始头算 logit 并做
  视角选择；之后把批内每个裁片以**原始 float64 字节**写入本次请求专属临时目录
  （`NV12_TRAIN_TMPDIR`，默认系统临时目录，文件名 `crop-<序号>.f64`）。
- 选择全部结束后，按 ≤ K 一组从临时文件读回**选中窗**累加梯度；请求结束
  `finally` 中删除整个临时目录。微批只是调度方式，K 不改变数学结果。
- 响应 `metrics` 如实记录三项要求的度量：
  - `conversion_count`：**裁窗转换总数**（每个裁窗恰好转换一次 = M）；
  - `crop_resident_peak_bytes`：**裁片驻留峰值**（微批块与梯度回填块的高水位，
    恰为 `min(K,M)` 张裁片向量字节；K=1 时恰为 1 张 `3HW*8`）；
  - `temp_file_peak_bytes` / `temp_file_count`：**临时文件峰值**（落盘裁片字节
    高水位 = M·`3HW`·8）与文件数；另含 `microbatch_sizes`（短尾可见，如
    K=4、M=9 → `[4,4,1]`）、`temp_dir`、`elapsed_ms`。

### 响应（节选）

```json
{
  "ok": true,
  "loss": 0.6397805881968808,
  "workpiece_ids": ["WP-A", "WP-B", "WP-C", "WP-D", "WP-E"],
  "selected_crop_indices": [0, 1, 3, 6, 8],
  "selected_views": [
    {"workpiece_id": "WP-A", "label": 1, "crop_index": 0, "crop_index_1based": 1,
     "score": 0.06564794037967185, "valid_crop_indices": [0, 2], "num_valid_views": 2}
  ],
  "weights": [-0.02779297, 0.00014792, "... 768 个新 float64 参数 ..."],
  "bias": 0.06289272189057063, "initial_bias": 0.05, "learning_rate": 0.1,
  "gradient_bias": -0.1289272189057063,
  "metrics": {
    "precision": "float64", "micro_batch_k": 4, "total_crops": 9,
    "feature_dim": 768, "crop_shape": [16, 16],
    "microbatch_count": 3, "microbatch_sizes": [4, 4, 1],
    "conversion_count": 9,
    "crop_resident_peak_bytes": 24576, "crop_resident_peak_mib": 0.023438,
    "temp_file_peak_bytes": 55296, "temp_file_peak_mib": 0.052734,
    "temp_file_count": 9, "temp_dir": "/tmp/nv12-train-xxxx", "elapsed_ms": 2.7061
  }
}
```

### 与 CPU PyTorch 整批对照（K=1 与短尾批 K=4）

对照小样 `tools/train_sample.py`（种子 `20261208`，纯标准库确定性生成）：
2 帧（`tf-a` 48×48 紧 stride；`tf-b` 32×32 但 40 字节 stride + `0xAA/0xDE`
填充）、**9 个 16×16 裁窗、5 个工件**；请求顺序为
`A B A C B D D C E`（工件交错）。其中 WP-A 的窗 0/2 是同几何同像素的完全
同分重复窗、WP-B 的窗 1/4 同理；WP-D 的窗 5 为 `(-16,-16)` 整窗越界（无效）、
窗 6 是其唯一有效视角；WP-C 的窗 7 在 (20,20) 部分越界。初始权重为 768 个
确定性高斯值（σ=0.02），`bias=0.05`、`lr=0.1`。

独立参考 `tools/torch_ref.py` 用 eager CPU PyTorch **float64 整批**完成同一
转换/选择/BCE/SGD（`torch.argmax` 天然返回首个最大值，即同分取最前）。
`tools/verify_train_parity.py` 分别以 K=1（`[1]*9`）和 K=4（`[4,4,1]` 短尾）
调用服务（TestClient 或真实 HTTP），逐项比对并核对全部语义/指标/回滚。
2026-12-08 在本机沙箱（Python 3.11.2 / NumPy 2.2.1 / torch 2.15.0+cpu，
真实 `uvicorn` HTTP）的最近一次报告 `reports/train_parity_report.json`：

| 配置 | loss 绝对差 | 权重 768 项最大绝对差 | bias 绝对差 | 选中序号 | 驻留峰值 | 临时峰值 | 转换总数 | 判定 |
|---|---:|---:|---:|---|---:|---:|---:|---|
| K=1（9 个单窗微批） | `0.0` | `6.94e-18` | `1.39e-17` | `[0,1,3,6,8]` | 6,144 B（1 张） | 55,296 B | 9 | **PASS ≤1e-6** |
| K=4（`[4,4,1]` 短尾） | `0.0` | `6.94e-18` | `1.39e-17` | `[0,1,3,6,8]` | 24,576 B（4 张） | 55,296 B | 9 | **PASS ≤1e-6** |

差异仅为 float64 归约顺序导致的 1–2 个 ULP；两次 K 配置与 PyTorch 参考的损失
均为 `0.6397805881968808`，新偏置 `0.0628927218905706x`。同一次运行还实测
4 类回滚经 HTTP 返回 `400` 且错误码分别为 `LABEL_MISSING` / `NO_VALID_VIEW` /
`WEIGHTS_SHAPE_MISMATCH` / `K_INVALID`，响应无任何新参数。

复现对拍（服务本身不需要 torch）：

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements-dev.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU 参考
make train-fixture                       # 生成 fixtures/train_sample_request.json
make train-parity                        # TestClient 进程内对拍 -> reports/train_parity_report.json
# 或先启动服务再走真实 HTTP：
make run &                               # 或 docker compose up --build api
PYTHON=.venv/bin/python BASE_URL=http://127.0.0.1:8000 bash scripts/run_train_parity.sh
```

无 torch 环境下，`tests/test_train_step.py` 内置独立 NumPy 整批 oracle，以
`atol=1e-12` 核对 K=1/2/4/9 的数值与 K 无关性，并覆盖全部选择/回滚/指标契约；
安装 torch 后 `tests/test_train_torch_parity.py` 自动追加题设的 1e-6 PyTorch
对拍（`pytest tests -q` 共 33 个用例全绿）。

### 训练接口调用示例

```bash
# 容器外宿主执行（示例纯标准库，无需安装 numpy/torch）
python3 examples/train_step_example.py --base-url http://localhost:8000 --k 1
python3 examples/train_step_example.py --base-url http://localhost:8000 --k 4
bash examples/train_curl_example.sh     # K=4 样例 + 缺标签回滚演示
# 或在 Compose 网络内用一次性 profile 服务跑 K=1 示例：
docker compose --profile train-example run --rm train-example
```

## 固定夹具与基准结果摘要

夹具（`tools/generate_fixture.py`，种子 `20261208`，确定性）：

| 帧号 | 宽×高 | Y/UV 步长 | 覆盖点 |
|---|---|---|---|
| cam-a-f1 | 320×240 | 320/320 | 小帧、奇数起点、越界窗 |
| cam-b-f2 | 640×480 | 656/656 | 行尾 16B 填充、5 个高度重叠窗、越界簇 |
| cam-c-f3 | 1280×720 | 1280/1296 | 稀疏大帧窗、UV 填充、右下越界、重复几何 |
| cam-d-f4 | 256×256 | 288/272 | Y/UV 不同步长与填充 |

共 **15 个 224×224 裁窗**（4 个稀疏、4 个重叠簇 + 1 个近距重叠、越界、奇数起点、
1 组同几何不同工件号）。

本机（Intel i5-8279U @2.40GHz，8 逻辑核，Linux 7.0，g++ 12.2 `-O2`）
预热 20 次、计时 200 轮交替采样的最近一次报告 `reports/benchmark_report.json`
（2026-12-08 16:57 UTC 生成；多次运行中位值在 ±15% 内波动）：

| 路径 | 中位耗时 | 最小 | 均值 | p95 | 峰值临时内存 |
|---|---:|---:|---:|---:|---:|
| **融合直转（服务热路径）** | **11.33 ms** | 10.09 | 11.92 | 15.08 | **0 B** |
| 先整帧 RGB float 再裁窗（基线） | 15.98 ms | 13.93 | 17.14 | 22.99 | 11,059,200 B（10.55 MiB） |

- 中位加速比 **1.41×**；逐值比对 **2,257,920 / 2,257,920 完全相等，0 个位级差异**。
- 基线临时内存为最大被引用整帧 `1280×720×3×float32 = 11,059,200 B`；
  4 个帧各分配一次（累计 16,453,632 B），输入 NV12 与两份最终张量均未计入。
- 另：FastAPI 实跑时 C++ 内核调用本身约 11.9 ms（`examples/curl_example.sh` 实测
  `native_ms=11.8564`）；API 输出与独立 NumPy 参考在本机也为 2,257,920 值逐位相同。

> 耗时随机器负载有 ±15% 级波动，复现请以你机器上 `scripts/run_bench.sh` 的报告为准。

## 配置

| 环境变量 | 默认 | 说明 |
|---|---|---|
| `NV12_LIB_PATH` | `<repo>/build/libnv12batch.so`，其次 `/app/build/...` | C++ 共享库路径 |
| `NV12_MAX_BATCH_BYTES` | `268435456`（256 MiB） | 转换接口输出张量字节上限 |
| `NV12_TRAIN_TMPDIR` | 系统临时目录（`tempfile` 默认） | 训练微批裁片临时落盘目录；请求结束自动清理 |

## 测试

`tests/`（**33 个用例**，本轮新增 19 个训练相关用例）覆盖：

- 原有转换服务：健康检查；夹具全量 15 窗的形状/顺序/值域/与 NumPy 参考
  逐值一致/越界精确零；请求逆序时张量行随请求重排且位级一致；全部整批拒绝场景
  （帧号缺失、Y/UV 长度不符、奇数宽高、裁窗不等大、帧号重复、空 crops、错误
  Content-Type）；带填充垃圾字节的小帧 + 奇数起点 + 全越界窗的手工语义核对；
  multipart 上传；基准二进制自身的报告契约（PASS、0 差异、内存数字）。
- 训练接口 `tests/test_train_step.py`（16 例，无需 torch）：K=1/2/4/9 与独立
  NumPy 整批 oracle 在 `atol=1e-12` 下一致且 K 无关；交错小样的同分裁决
  （WP-A→0、WP-B→1）与唯一有效视角（WP-D→6、WP-E→8）；微批 `[4,4,1]`
  短尾与驻留/临时峰值度量（K=1 恰 1 张、K=4 恰 4 张、临时峰值 9 张）、临时目录
  清理；`LABEL_MISSING`/`NO_VALID_VIEW`/`WEIGHTS_SHAPE_MISMATCH`/`K_INVALID`/
  `LABEL_VALUE_INVALID` 回滚且错误体无新参数；列表标签与 `lr`/`K`/`w`/`b`
  别名；415；复用 NV12 拒绝码。
- 训练对拍 `tests/test_train_torch_parity.py`（3 例，无 torch 自动 skip）：
  K=1 与 K=4 对 CPU PyTorch float64 整批参考的损失/768 项权重/偏置逐项
  绝对差 ≤ 1e-6（实测 ~1e-17），选中序号完全一致。

```bash
pip install -r requirements-dev.txt        # 含 numpy/pytest/httpx（训练测试必需 numpy）
make test PYTHON=python3
# 追加 PyTorch 1e-6 对拍（可选，见 requirements-train-verify.txt）：
pip install torch --index-url https://download.pytorch.org/whl/cpu
PYTHON=python3 python -m pytest tests/test_train_torch_parity.py -q
# 一键全流程（构建+夹具+基准+pytest+真实 uvicorn+两个示例+可选 torch 对拍）：
PYTHON=/path/to/venv/bin/python bash scripts/selftest.sh
```
