# 交付报告：多相机 NV12 批量裁窗 → C++ RGB float32 NCHW 服务

日期：2026-12-08　分支：`main`（工作区交付，未做 git commit，按约定等用户确认后再提交）

## 1. 任务要求 → 交付对照

| # | 要求 | 交付物 / 落实位置 | 状态 |
|---|---|---|---|
| 1 | FastAPI 接收带帧号的 NV12 原始帧、宽高、Y/UV 行步长，宽高为偶数 | `app/main.py`、`app/schemas.py`、`app/service.py`；JSON(base64) 与 multipart 两种协议；偶数校验 `BAD_DIMENSIONS`（Python + C++ 双校验） | ✅ 实测 |
| 2 | 每个裁窗带帧号和工件号，裁窗等大 | `CropIn.frame_id/workpiece_id/...`；`CROP_SIZE_MISMATCH` 整批拒绝；C++ 也校验等大 | ✅ 实测 |
| 3 | C++ 批量转 RGB 顺序 float32 NCHW，按请求顺序回传张量与工件号 | `cpp/nv12_core.cpp::nv12_convert_fused`（C ABI）→ `app/native.py` ctypes → `BatchResponse.tensor_b64` + `workpiece_ids`；逆序请求测试证明行序随请求 | ✅ 实测 |
| 4 | UV 按所选原帧坐标取样，允许奇数起点 | `cpp/color.h::chroma_index`（`floor(s/2)` 作用于 `x0+i/y0+j`）；不做偶数对齐；`test_stride_padding...` 核对 (1,1) 起点具体像素 | ✅ 实测 |
| 5 | 越界位置填 0；行尾填充字节不能当像素 | 越界三通道精确写 `0.0f`；全部按 stride 寻址；夹具填充 `0xAA/0xDE` 垃圾；测试断言越界区全 0、填充不影响结果 | ✅ 实测 |
| 6 | BT.601 有限范围公式，夹 0~255 后 /255 | `cpp/color.h::yuv_to_rgb255`（标准系数 1.164/1.596/−0.392/−0.813/2.017，Y−16、C−128）+ `normalize255`；NumPy 参考同式 | ✅ 逐值一致 |
| 7 | 帧号找不到或平面长度不符退回整批 | 转换前完成全部校验；`FRAME_NOT_FOUND` / `PLANE_LENGTH_MISMATCH`（含 expected/actual）返回 400，无部分张量；4 个专项测试 | ✅ 实测 |
| 8 | 热路径不生成整帧 RGB 中间图 | 融合内核直接写调用方 NCHW 输出；基准内存统计融合路径临时峰值 = 0 B；代码中无整帧缓冲 | ✅ 代码+度量 |
| 9 | 固定夹具含稀疏、重叠裁窗 | `tools/generate_fixture.py`（种子 20261208）生成 4 帧 + 15 个 224² 窗：大帧稀疏窗、5 窗重叠簇、奇数起点、右下越界、stride 填充、同几何不同工件号 | ✅ 已生成并入库于工作区 `fixtures/` |
| 10 | 同机预热后与「C++ 先整帧再裁窗」基线逐值比对 | `cpp/bench.cpp` + `nv12_convert_baseline`（共享 `color.h`）；20 预热 + 200 交替计时；2,257,920 值 **0 个位级差异** | ✅ PASS |
| 11 | 报告两路原生耗时与峰值临时内存（扣除输入和最终张量） | `reports/benchmark_report.json` + 控制台表格；自定义临时缓冲记账，输入平面/输出张量不计；另附 `ru_maxrss` 思路但未混入 headline | ✅ 见 §3 |
| 12 | Docker Compose 启动 + 可调用 API 示例 | `Dockerfile`（多阶段）、`docker-compose.yml`（api + bench profile）、`examples/call_api.py`（纯标准库）、`examples/curl_example.sh` | ✅ 文件齐备；原生等价验证通过（沙箱无 Docker，见 §5） |
| 13 | 交付前核对改动、自测关键场景、写清完成内容/实测/未完成项 | 本文件 + `README.md`；`scripts/selftest.sh` 一键全流程；14 个 pytest 全绿 | ✅ |

## 2. 完成内容概览

**服务链路**：HTTP(JSON/multipart) → Pydantic 模型（base64 字符串或原始字节统一解码）
→ `service.py` 整批语义校验（帧号唯一/存在、偶数宽高、stride≥宽、平面长度严格等于
`h*y_stride` 与 `(h/2)*uv_stride`、裁窗等大、输出上限 256 MiB）
→ ctypes 调用 `libnv12batch.so` 的融合 C++ 内核
→ 返回 base64(float32 小端 NCHW)、`tensor_shape`、`workpiece_ids`、C++ 内核自身耗时。

**C++ 两路实现共用同一份像素数学 `cpp/color.h`**，保证比对公平且位级一致：

- 融合路径 `nv12_convert_fused`：每个裁窗像素直接按原帧坐标取 Y/UV，越界写 0，
  转色→夹取→归一化→直接写 NCHW 三个平面；无任何整帧/整图临时缓冲。
- 基线 `nv12_convert_baseline`：按首次引用顺序逐帧把**整帧**转成 packed float32 RGB
  （夹取后的 0~255 值，不做 uint8 量化，因此与融合路径算术完全同构），再从该临时图
  裁窗归一化；用 `nv12_mem_stats_t` 记录临时缓冲峰值/累计/个数。

**基准程序** `cpp/bench.cpp`：解析 `fixtures/bench_manifest.tsv` 与原始平面文件，
同进程同输入，20 次预热后 200 轮交替计时（steady_clock，每轮一次完整批调用），
输出 median/min/mean/p95、加速比、内存、逐值比对（精确 `!=` 计数 + 最大绝对差），
写 `reports/benchmark_report.json`，比对失败时退出码 1。

**测试** `tests/`（14 用例）：夹具全量端到端 + 独立 NumPy 参考 parity；逆序请求行重排
且位级一致；健康检查；7 类拒绝场景；填充垃圾/奇数起点/全越界小帧的手工语义；
multipart；基准二进制报告契约（含基线峰值必须等于 1280×720×3×4=11,059,200 B、
4 个临时缓冲）。

**工程化**：`Makefile`（lib/bench-bin/fixture/bench/test/run/selftest/clean）、
`scripts/` 三个脚本、`requirements.txt`（运行时 4 个钉版本依赖）、
`requirements-dev.txt`（加 numpy/pytest/httpx）、Docker 多阶段构建与 compose、
`.dockerignore`/`.gitignore`、中文 README（契约/语义/复现）。

## 3. 实测结果（本机沙箱）

环境：Linux 7.0.0-42-generic x86_64，Intel Core i5-8279U @2.40GHz（8 逻辑核，
容器/沙箱负载有波动），g++ 12.2.0（`-std=c++17 -O2 -Wall -Wextra -Wpedantic`，
零警告），Python 3.11.2；FastAPI 0.115.6 / Pydantic 2.10.4 / uvicorn 0.34.0 /
python-multipart 0.0.20 / NumPy 2.2.1 / pytest 8.3.4 / httpx 0.28.1
（依赖装在 `/tmp/venvtest`，非仓库内容）。

### 3.1 原生基准（`reports/benchmark_report.json`，2026-12-08 16:57 UTC，20 预热/200 计时）

```
批大小: 4 帧 / 15 窗 / 224x224 / 张量 [15,3,224,224] float32 = 9,031,680 B
路径                              median(ms)  min(ms)   mean(ms)  p95(ms)   峰值临时内存
融合直转（服务热路径）               11.33      10.09     11.92     15.08      0 B (0 MiB)
先整帧再裁窗（基线）                 15.98      13.93     17.14     22.99      11,059,200 B (10.55 MiB)
中位加速比 1.410x
逐值比对: 2,257,920/2,257,920 相等，exact mismatches=0，max|diff|=0  → status PASS
基线临时缓冲: 4 个（每被引用帧一个整帧 RGB float），累计分配 16,453,632 B
```

多次运行（16:49、16:52、16:57）融合中位在 10.9~12.3 ms、基线 15.3~17.3 ms，
结论稳定：融合路径更快且临时内存为零；基线峰值即最大整帧
`cam-c-f3 1280×720×3×4 B`。内存统计只含 C++ 临时堆缓冲，输入 NV12 平面
（2,084,224 B）与两路各 9,031,680 B 输出张量均未计入。

### 3.2 自动化测试

```
$ PYTHON=/tmp/venvtest/bin/python bash scripts/selftest.sh   # 退出码 0
[4/5] pytest: 14 passed, 1 warning in ~2.1s
[3/5] 基准: parity PASS（0 mismatch）
[5/5] 真实 uvicorn(127.0.0.1:8000) + examples/call_api.py: PASS
      shape=[15,3,224,224]，工件号顺序与请求一致，值范围 [0,1]
      WP-SPARSE-01 与同几何的 WP-DUP-01 统计完全相同（顺序/重复几何正确）
```

另外用 TestClient 做的独立量化：**API 返回张量与 `app/reference.py` NumPy 参考
在全量夹具上 2,257,920 个 float32 值最大绝对差 = 0.0（逐位相同）**
（pytest 中保留 `atol=5e-6` 容差以兼容不同编译器/硬件的舍入差异）。

### 3.3 真实 HTTP / 示例

- `GET /healthz` → 200，`native_library=/workspace/build/libnv12batch.so`
  （Docker 内为 `/app/build/libnv12batch.so`，代码含该回退路径）。
- `examples/curl_example.sh` 对真实 uvicorn POST `fixtures/sample_request.json`
  → 200，`tensor_shape [15,3,224,224]`，15 个工件号顺序正确，
  `native_ms=11.8564`（仅 C++ 调用计时，与基准融合中位一致）。
- 按 Docker CMD 形态验证：直接用 `uvicorn app.main:app` 控制台脚本、不设
  `PYTHONPATH`、工作目录为仓库根，健康检查 200、启动无错误。
- 关键拒绝场景经 HTTP 实测返回结构化 400：未知帧号 `FRAME_NOT_FOUND`、
  Y 少 1 字节 `PLANE_LENGTH_MISMATCH(expected 4096 actual 4095)`、
  UV 长度错误、奇数宽 `BAD_DIMENSIONS`、裁窗不等大 `CROP_SIZE_MISMATCH`、
  重复帧号、空 crops 422、错误 Content-Type 415、multipart 上传 200 且与参考一致。

## 4. 交付前核对

- `git status`：仓库初始提交 `f424b34` 之后的全部新增文件均在工作区
  （`app/ cpp/ tools/ examples/ tests/ scripts/ fixtures/ reports/`、
  `Dockerfile docker-compose.yml Makefile requirements*.txt README.md DELIVERY.md
  .dockerignore .gitignore`）；未跟踪文件即本次全部交付物，无意外改动既有文件
  （初始仓库只有 `.git`）。
- C++ 以 `-Wall -Wextra -Wpedantic` 编译零警告；`bash -n` 校验全部 shell 脚本；
  `python -m compileall` 通过；docker-compose YAML 经 PyYAML 解析通过。
- 已清理一次性产物（`reports/api_response.json`、临时 uvicorn 日志、`__pycache__`、
  `.pytest_cache`）；保留 `reports/benchmark_report.json` 作为实测证据。
- 复现入口：`bash scripts/selftest.sh`（设置 `PYTHON` 指向装有
  `requirements-dev.txt` 的解释器），或 Docker：
  `docker compose up --build api` + `python3 examples/call_api.py`，
  基准：`docker compose --profile bench run --rm bench`。

## 5. 未完成项 / 限制（如实说明）

1. **本沙箱没有 Docker 守护进程，也没有 docker/podman 二进制**，因此
   `docker compose build/up` 未在本机实际执行。已用等价方式验证 Dockerfile 的每个
   关键环节：同一 g++ 12 与 `-O2` 编译命令产出 `.so`/bench（零警告并跑通）；
   钉版本 Python 依赖在 Python 3.11（与 `python:3.11-slim-bookworm` 同小版本、
   同为 Debian 12/glibc 2.36）中安装并跑通全部服务/测试；按镜像 CMD 形态启动
   uvicorn 成功。在有 Docker 的环境中应先执行一次 `docker compose up --build` 复核。
2. 任务范围是**张量制备与回传**，不含复判模型本身的推理调用；服务输出即模型输入，
   未集成具体模型/推理运行时（按题意未要求）。
3. 性能数字来自较弱的共享沙箱 CPU（i5-8279U 笔记本 U + 可能的调度噪声），
   绝对值不代表产线机器；两种路径同机同进程同输入的**相对比较与内存结论**有效，
   产线验收请用 `scripts/run_bench.sh` 在目标机以更大 `WARMUP/ITERS` 复跑。
4. JSON 传输使用 base64（体积约 +33%），对夹具规模（~2 MB 平面）无压力；
   已额外提供 multipart 原始平面上传协议供大帧场景使用，但未实现分块/流式解析，
   超大批量受 `NV12_MAX_BATCH_BYTES`（默认 256 MiB 输出）保护。
5. 未做 git commit/push（用户未要求）；如需提交，提交信息将按要求附带
   `Co-Authored-By: Claude Code <noreply@anthropic.com>`。

---

# 第二轮交付（2026-12-08 晚）：单步训练 API —— 最佳视角选择 + float64 SGD + 微批 K

本轮需求原文要点：在旧 JSON 接口格式的 NV12 帧/等大裁窗之上，新增单步训练 API，
接收每件 0/1 标签、线性头初始权重与偏置、学习率、微批上限 K；线性头对展平 RGB
裁片算 logit；每件取最高分有效视角、同分取请求中靠前窗；整窗越界不计；缺标签或
有标签却无有效视角则整步退回、不给新参数；按工件等权 BCE、float64 一次 SGD；
返回损失、新参数、每件选中窗序号；微批一次最多转换 K 窗、裁片像素驻留最多 K 张；
用工件交错且含同分的小样跑 K=1 与短尾批配置，与 CPU PyTorch 整批对照逐项差
≤1e-6；记录裁片驻留峰值、裁窗转换总数、临时文件峰值；Docker Compose 启动并附
API 示例；收尾核对并试跑关键场景，写清完成内容/实测/余项。

## 6. 需求 → 交付对照（第二轮）

| # | 要求 | 交付物 / 落实位置 | 状态 |
|---|---|---|---|
| 1 | 新单步训练 API，沿用旧 JSON NV12 帧+等大裁窗格式 | `POST /v1/train/step` 及 5 个别名（`/api/v1/train/step`、`/v1/train-step`、`/v1/train`、`/api/train/step`、`/train/step`）；`app/main.py::_train_dispatch`、`app/schemas.py::TrainStepRequest`；帧/裁窗校验复用从 `app/service.py` 抽出的 `validate_frames_crops`（与转换接口同一套校验） | ✅ 实测 |
| 2 | 每件 0/1 标签 | `labels` 接受 `{wp:0/1}` 或 `[{workpiece_id,label}]`，别名 `workpiece_labels/label_map/y`；`normalize_labels` 校验值域（拒绝 2、0.5 等）与覆盖 | ✅ 实测 |
| 3 | 初始权重/偏置/学习率/K | `weights`（长度须恰为 3H W、全有限，别名 `weight/initial_weights/w/W` 等）、`bias`（默认 0，别名 `b/bias0`）、`learning_rate`（必填 ≥0，别名 `lr/eta`）、`micro_batch_k`（≥1 整数，别名 `k/K/microbatch_k`，缺省=M） | ✅ 实测 |
| 4 | 线性头给展平 RGB 裁片算 logit | `app/training.py::convert_crop_f64_into` 输出通道主序展平向量（= NCHW `[3,H,W].reshape(-1)`），`z = x @ w0 + b0`，全程 float64 | ✅ 与 torch 逐位级一致 |
| 5 | 每件最高分有效视角；同分取请求靠前窗 | 升序遍历 crop、仅 `score > best` 严格替换；小样 WP-A 窗 0/2、WP-B 窗 1/4 为精确同分重复窗，实测选中 0 与 1 | ✅ 实测 |
| 6 | 整窗越界不计 | `window_fully_outside`：`x+w<=0 or x>=W or y+h<=0 or y>=H`；小样 WP-D 窗 5 `(-16,-16,16,16)` 判无效，窗 6 唯一有效被选中；部分越界窗（WP-C 窗 7）仍有效且越界像素精确 0 | ✅ 实测 |
| 7 | 缺标签/有标签无有效视角 → 整步退回、不给新参数 | 所有训练专属校验与 `NO_VALID_VIEW` 预检在创建临时目录/转换之前；统一 `BatchRejected` 400 信封（`LABEL_MISSING`/`LABEL_VALUE_INVALID`/`NO_VALID_VIEW`/`WEIGHTS_*`/`K_INVALID` 等）；错误体无 `loss/weights`；服务无状态不存参数；4 类回滚经真实 HTTP 实测 | ✅ 实测 |
| 8 | 按工件等权 BCE，float64 一次 SGD | `stable_bce`（log-sum-exp 稳定式，同 `BCEWithLogits` 族）；`g=(1/P)Σ(σ(z)-y)x`、`b` 同理；`W'=W-lr*g`；NumPy float64 | ✅ 对拍 ~1e-17 |
| 9 | 返回损失、新参数、每件选中窗序号 | `TrainStepResponse`：`loss`、`weights[768]`、`bias`、`selected_crop_indices`（0-based，与 `workpiece_ids` 对齐）、`selected_views[]`（含 1-based、logit、全部有效窗序号） | ✅ 实测 |
| 10 | 微批一次最多转换 K 窗；裁片像素同时最多占 K 张内存 | 按 K 切批，每批一个 `(b,3HW) float64` 常驻块（b≤K），转换直接写入该块；梯度回填选中窗也按 ≤K 分组；`crop_resident_peak_bytes` 高水位记账：K=1→6,144 B（1 张），K=4→24,576 B（4 张） | ✅ 度量+测试 |
| 11 | 记录裁片驻留峰值、裁窗转换总数、临时文件峰值 | 响应 `metrics`：`crop_resident_peak_bytes`、`conversion_count`（=M，每窗恰好转换一次=9）、`temp_file_peak_bytes`（=M·3HW·8=55,296 B）+ `temp_file_count`/`microbatch_sizes`/`temp_dir`/`elapsed_ms`；报告落 `reports/train_parity_report.json` | ✅ 实测 |
| 12 | 临时文件机制 | 每微批转换+打分后把裁片以原始 float64 写入请求专属 `mkdtemp` 目录（`NV12_TRAIN_TMPDIR`），选择完成后按 K 组读回选中窗累加梯度，`finally` 删除目录；测试断言响应后目录不存在 | ✅ 实测 |
| 13 | 交错+含同分小样；K=1 与短尾配置；CPU PyTorch 整批对照 ≤1e-6 | `tools/train_sample.py`（种子 20261208，2 帧含 stride 填充、9 窗、5 工件、顺序 A B A C B D D C E、两对同分、整窗/部分越界）；`tools/torch_ref.py` 独立 eager CPU PyTorch float64 整批；`tools/verify_train_parity.py` 跑 K=1 `[1]*9` 与 K=4 `[4,4,1]`；真实 HTTP 下 loss 差 `0.0`、权重最大逐项差 `6.94e-18`、bias 差 `1.39e-17`（阈值 1e-6），选中 `[0,1,3,6,8]` 完全一致，报告 `status=PASS` | ✅ 实测 |
| 14 | Docker Compose 启动 + API 调用示例 | `docker-compose.yml`  api 增加 `NV12_TRAIN_TMPDIR` 并新增 `train-example` profile 一次性服务（compose 网络内访问 `http://api:8000` 跑 K=1 示例）；`examples/train_step_example.py`（纯标准库）、`examples/train_curl_example.sh`；README 增补完整契约/语义/复现章节 | ✅ 文件齐备；compose YAML 解析通过；沙箱无 Docker 守护，未实际 build（见 §10） |
| 15 | 收尾核对改动、试跑关键场景、写清完成/实测/余项 | 全量 `bash scripts/selftest.sh` 退出 0（33 pytest、原生 parity、真实 uvicorn、转换示例、训练示例、HTTP PyTorch 对拍）；本文件 §8–§10 | ✅ |

## 7. 本轮完成内容概览

**新增服务链路**：HTTP JSON → `TrainStepRequest`（Pydantic + before-validator
做字段别名归一）→ `process_train_step`：复用 `validate_frames_crops` 完成全部
NV12 信封校验 → 标签/权重/标量/K 归一与校验 → `execute_training_step`：
几何有效性预检（失败不建临时目录）→ 逐 K 微批 float64 转换（`convert_crop_f64_into`，
与 C++/NumPy 参考同一套 UV 映射、奇数起点、stride 寻址、BT.601 有限范围、越界
精确零语义，但算术在 float64）→ 初始头打分 + 严格大于保序选优 → 裁片原始
float64 落盘 → 按 K 组读回选中窗做稳定 BCE 与梯度累加 → 一次 SGD → 组装响应；
临时目录 `finally` 清理。

**关键工程取舍**：

- 训练数值路径用独立 NumPy float64 实现而非 C++ float32 内核，以满足与
  PyTorch float64 整批参考 1e-6 的逐项对照（实测差为 ULP 级 ~1e-17）；转换
  语义与既有三方一致，且训练接口不依赖 `libnv12batch.so`（健康检查/转换接口
  仍正常使用原生库）。
- 临时落盘使「全量裁片像素不常驻内存」可被真实度量：驻留峰值只计微批块/梯度
  回填块（≤K 张），临时峰值为全部 M 张裁片的 float64 字节；每窗只转换一次，
  转换总数=M。
- PyTorch 仅存在于校验工具与可选 pytest，**不进运行时依赖/API 镜像**；
  `requirements.txt` 仅新增 `numpy==2.2.1`。无 torch 时 `tests/test_train_step.py`
  用内置独立 NumPy 整批 oracle 做 1e-12 级核对，`test_train_torch_parity.py`
  自动 skip。

**新增/改动文件**：

- 新增：`app/training.py`；`tools/__init__.py`、`tools/train_sample.py`、
  `tools/torch_ref.py`、`tools/verify_train_parity.py`；
  `examples/train_step_example.py`、`examples/train_curl_example.sh`；
  `tests/test_train_step.py`（16 例）、`tests/test_train_torch_parity.py`（3 例）；
  `scripts/run_train_parity.sh`；`requirements-train-verify.txt`；
  `fixtures/train_sample_request.json`（K=4 小样请求，29 KB）；
  `reports/train_parity_report.json`（对拍证据）。
- 改动：`app/schemas.py`（训练请求/响应模型与别名）、`app/main.py`（训练路由
  与根端点列表）、`app/service.py`（抽出 `validate_frames_crops` 共享校验，
  原 `_validate_and_prepare` 加 256 MiB 输出上限包装，行为不变）、
  `requirements.txt`（+numpy）、`docker-compose.yml`（+train-example profile、
  训练临时目录环境变量）、`Makefile`（+`train-fixture`/`train-parity`）、
  `scripts/selftest.sh`（扩为 6 步，含训练示例与可选 torch 对拍）、
  `.gitignore`（忽略训练一次性响应产物）、`README.md`（新增训练 API 完整章节、
  目录/配置/测试/Docker 更新）。

## 8. 实测结果（本轮沙箱）

环境：Linux 7.0.0-42-generic x86_64，Python 3.11.2（系统无 pip/venv，
用 get-pip 引导出 `/tmp/venv`，非仓库内容），NumPy 2.2.1、FastAPI 0.115.6、
Pydantic 2.10.4、uvicorn 0.34.0、httpx 0.28.1、pytest 8.3.4、
**torch 2.15.0+cpu**（`https://download.pytorch.org/whl/cpu`）；g++ 12.2
重新编译 `build/libnv12batch.so` 与 `build/nv12_bench`（零警告）。

### 8.1 题设 PyTorch 对拍（`reports/train_parity_report.json`，最终一次由
`scripts/selftest.sh` 经真实 uvicorn `http://127.0.0.1:8000` 跑出，
2026-12-08 19:54 UTC；19:50 对 8001 端口的独立手工运行数字完全相同）

小样：2 帧 / 9 个 16×16 窗 / 5 工件 / 特征维 768；标签
A=1,B=0,C=1,D=0,E=1；初始权重为种子 20261208 的 768 个 N(0,0.02) 高斯值；
bias=0.05、lr=0.1。PyTorch 整批参考损失 `0.6397805881968808`、新偏置
`0.06289272189057062`；选中 `[0,1,3,6,8]`，选中 logit
`[+0.06564794, -0.25746482, +0.18009953, -0.33500737, -0.23692421]`。

| 配置 | loss 绝对差 | 768 项权重最大逐项绝对差 | bias 绝对差 | 选中序号 | 微批 sizes | 驻留峰值 | 临时峰值 | 转换数 | 结论 |
|---|---:|---:|---:|---|---|---:|---:|---:|---|
| K=1 | 0.0 | **6.94e-18** | 1.39e-17 | `[0,1,3,6,8]` | `[1]×9` | 6,144 B（=1×768×8） | 55,296 B（=9 张） | 9 | PASS（≪1e-6） |
| K=4 短尾 | 0.0 | **6.94e-18** | 1.39e-17 | `[0,1,3,6,8]` | `[4,4,1]` | 24,576 B（=4×768×8） | 55,296 B（=9 张） | 9 | PASS（≪1e-6） |

语义核对全部通过：WP-A 同分对窗 0/2 → 选 0；WP-B 同分对窗 1/4 → 选 1；
WP-D 整窗越界窗 5 被排除、选唯一有效窗 6；WP-E 选窗 8；WP-C 在窗 3/7
（后者部分越界）中按分数选窗 3。K=1 与 K=4 的损失/参数差异仅 ULP 级。

回滚场景经同一真实 HTTP 链路实测（报告 `rollback` 段）：
`missing_label → 400 LABEL_MISSING`（details 含 `['WP-D']`）、
`no_valid_view → 400 NO_VALID_VIEW`、`bad_weights（少 3 项）→ 400
WEIGHTS_SHAPE_MISMATCH`、`bad_k=0 → 400 K_INVALID`，且响应均无
`weights/loss/selected_crop_indices`。另在 pytest 中覆盖标签值 2/0.5 →
`LABEL_VALUE_INVALID`、非 JSON Content-Type → 415、未知帧号 →
`FRAME_NOT_FOUND`、不等裁窗 → `CROP_SIZE_MISMATCH`、别名路径
`/api/v1/train/step` 与 `lr/K/w/b/workpiece_labels` 别名等价。

### 8.2 自动化测试

```
$ PYTHON=/tmp/venv/bin/python bash scripts/selftest.sh   # 退出码 0
[4/6] pytest: 33 passed, 1 warning in 4.12s
```

33 = 原 14（转换服务/基准契约，含本轮 service 重构后回归）+ 新增 19
（`test_train_step.py` 16 + `test_train_torch_parity.py` 3，torch 已装故
1e-6 对拍实际执行）。单独复跑 `tests/test_train_step.py` +
`tests/test_train_torch_parity.py`：19 passed；全量 `tests/`：33 passed。

### 8.3 真实 HTTP 与示例

- 用与镜像 CMD 同形态的 `PYTHONPATH=/workspace ... python -m uvicorn
  app.main:app --host 127.0.0.1 --port 8000/8001` 实跑：`/healthz` 200 且
  `native_library=/workspace/build/libnv12batch.so`。
- `examples/train_step_example.py --k 1` 对真实 uvicorn → `[train-example]
  PASS`，打印损失 `0.639780588197`、新偏置 `0.062892721891`、每件选中窗与
  全部指标；K=1 核心计时 3.9–7.1 ms（含 9 次临时写/读，小样规模）。
- `examples/train_curl_example.sh`（K=4 夹具）→ 200，`microbatch_sizes
  [4,4,1]`、驻留 24,576 B、临时峰值 55,296 B；脚本末尾缺标签回滚演示实测
  `HTTP 400` + `LABEL_MISSING`。
- 回归：同一服务器上 `examples/call_api.py`（全量 15 个 224² 夹具窗）→
  `[example] PASS`，值域 `[0,1]`、顺序正确；服务日志无 traceback。
- `make train-fixture PYTHON=/tmp/venv/bin/python` 与
  `PYTHON=... BASE_URL=... bash scripts/run_train_parity.sh` 均退出 0；
  `docker-compose.yml` 经 PyYAML 解析，服务列表 `api/bench/train-example`，
  train-example 命令与 `http://api:8000` 网络引用正确；全部新增/改动 Python
  通过 `compileall`，两个 shell 脚本 `bash -n` 通过。
- selftest 顺带重跑原生基准：逐值比对仍 **2,257,920/2,257,920、0 mismatch**；
  融合中位 11.77 ms、基线 16.62 ms（与首轮 11.33/15.98 同波动区间），临时
  峰值仍为融合 0 B、基线 11,059,200 B / 4 个缓冲。

## 9. 交付前核对（第二轮）

- 改动均在工作区：新增训练模块/工具/示例/测试/脚本/依赖说明/小样与报告；
  对既有文件的改动为向后兼容的增量（`service.py` 仅抽取函数并保留原包装与
  256 MiB 上限；`main.py` 仅追加路由；README/DELIVERY/Makefile/compose/
  selftest/.gitignore/requirements 增量更新）。
- 关键场景均已实际试跑：K=1、K=4 短尾、K=2 别名、K=9/K=100 单批、同分裁决、
  整窗越界排除、部分越界零填、4+1 类回滚、415、NV12 既有拒绝码、真实 HTTP、
  两个示例脚本、一键 selftest。
- 一次性产物清理：停止了手工启动的 8001 uvicorn（selftest 的 8000 服务由
  trap 自动回收，当前无 uvicorn 进程、端口已释放）；`reports/` 保留
  `benchmark_report.json` 与 `train_parity_report.json` 两份证据；训练示例的
  响应/回滚临时 JSON 已加入 `.gitignore`；`__pycache__`/`.pytest_cache` 为
  常规缓存。
- 未做 git commit/push（用户未要求）；当前 git 工作区状态与会话开始时一致地
  表现为「归档初始提交 + 工作区交付物」，未触碰 `.git` 历史。

## 10. 余项 / 限制（第二轮，如实说明）

1. **本沙箱仍无 docker / docker compose 二进制与守护进程**（`which docker`
   无结果、`docker info` 失败），因此 `docker compose up --build api` 与
   `--profile train-example run` 未在本机实际执行。已用等价手段验证：镜像内
   同一 Python 3.11.2、同一钉版本依赖（`requirements.txt` 现含
   `numpy==2.2.1`，有 cp311 manylinux wheel）、同一 g++ 编译命令、按镜像
   CMD 形态实跑 uvicorn 并完成全部 HTTP 验证；compose YAML 解析与服务/命令/
   卷/环境变量已核对。在有 Docker 的环境应先执行
   `docker compose up --build api` 并跑
   `docker compose --profile train-example run --rm train-example` 复核。
2. **PyTorch 对拍环境是 `/tmp/venv`（沙箱临时虚拟环境）**，未写入仓库运行时
   依赖；`requirements-train-verify.txt` 仅给说明（torch≥2.2 + CPU index
   安装命令）。API 与测试主体不依赖 torch；CI 若要跑
   `test_train_torch_parity.py` 与 `run_train_parity.sh`，需按该文件安装
   CPU torch（本次实测版本 2.15.0+cpu）。
3. 训练路径的 float64 转换是**独立 NumPy 实现**而非 C++ 内核（精度契约要求
   float64 对拍）；其像素数学与 C++/NumPy 参考共用同一组语义公式并由测试与
   三方对拍锁定，但 C++ 内核尚未提供 float64 训练导出（按题意不需要）。
4. 度量中的 `crop_resident_peak_bytes` 是**裁片像素缓冲的显式记账高水位**
   （微批块/回填块的 `nbytes`），不含转换器内部逐窗坐标网格/通道临时数组与
   Python/NumPy 运行时本身的 RSS；`temp_file_peak_bytes` 是对临时目录
   `st_size` 的实测峰值汇总。两者定义已写入响应字段描述与 README，便于验收
   方按同一口径复核。
5. 小样规模刻意很小（16×16、9 窗）以保证 1e-6 对拍快速且确定性；更大裁窗/
   更多工件下微批内存上界仍为 K 张 `3HW*8` 字节、临时峰值为 M 张，公式与
   记账不变，但未在本沙箱做大规模压力/性能测试。
6. 未做 git commit（用户未要求）；如需提交，提交信息将按要求附带
   `Co-Authored-By: Claude Code <noreply@anthropic.com>`。
